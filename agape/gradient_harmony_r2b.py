"""R2B: bounded PCGrad and auxiliary gradient balancing; no promotion."""
import copy,json,os,random,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from tools import agape_combined_learning_r2a as a
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as n
from janus_model.model import ByteTokenizer as B
a.ROOT=Path("runtime/autodidact-r2b")
ARMS=("FIXED_SUM","PCGRAD_FIXED","PCGRAD_ADAPTIVE")
NAMES=("answer","explanation","consistency","replay")
WEIGHTS=(1.,.2,.1,.1)
PROTOCOL="30ac7bec4e35ff8b873627eb651353794cf0c5a2"
def need(ok,why):a.need(ok,why)
def freeze():
    a.freeze()
    p=a.plan()
    a.put("harmony-plan.json",{"schema":"janus.autodidact.r2b.plan.v1","source_plan":p["sha256"],"protocol_commit":PROTOCOL,"arms":ARMS,"weights":WEIGHTS,"steps":a.STEPS,"seed":a.SEED,"adaptive_min":.25,"adaptive_max":1.,"authority":False})
def components(model,p,ids,replay,g):
    terms=[[],[],[]]
    for i in ids:
        q=p["train"][i];y=a.label(q);target=torch.tensor([y])
        d=a.pair(model,a.question(q),[" yes"," no"])
        u,v=[a.pair(model,x,[" A"," B"]) for x in q["prompts"]]
        terms[0].append((F.cross_entropy(d.view(1,2),target)+F.cross_entropy(u.view(1,2),target)+F.cross_entropy(v.view(1,2),torch.tensor([1-y])))/3)
        terms[1].append(-a.native_seq(model,a.question(q)," "+a.reason(q))/len(B.encode(a.reason(q))))
        ul=u.log_softmax(0);vl=v.log_softmax(0)
        terms[2].append((ul[0]-vl[1]).square()+(ul[1]-vl[0]).square())
    x,y=n.batch_from(replay,2,model.config.context_length,g)
    _,old=model(x,y)
    return [torch.stack(q).mean() for q in terms]+[old]
def flat_grads(losses,params):
    out=[]
    for k,(loss,w) in enumerate(zip(losses,WEIGHTS)):
        need(torch.isfinite(loss).item(),"LOSS")
        grads=torch.autograd.grad(loss*w,params,retain_graph=k<len(losses)-1,allow_unused=True)
        v=torch.cat([(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1) for p,g in zip(params,grads)])
        need(torch.isfinite(v).all().item(),"GRADIENT")
        out.append(v)
    return out
def combine(raw,arm,rng):
    norms=[float(x.norm()) for x in raw]
    cos={}
    for i in range(len(raw)):
        for j in range(i+1,len(raw)):
            den=norms[i]*norms[j]
            cos[NAMES[i]+"/"+NAMES[j]]=float(torch.dot(raw[i],raw[j]))/den if den>0 else None
    scales=[1.]+[max(.25,min(1.,norms[0]/v)) if v>0 else 1. for v in norms[1:]] if arm=="PCGRAD_ADAPTIVE" else [1.]*4
    weighted=[v*s for v,s in zip(raw,scales)]
    projected=[x.clone() for x in weighted];count=0
    if arm!="FIXED_SUM":
        for i,x in enumerate(projected):
            js=[j for j in range(4) if j!=i];rng.shuffle(js)
            for j in js:
                v=weighted[j];dot=torch.dot(x,v);den=torch.dot(v,v)
                if dot.item()<0 and den.item()>0:
                    x.sub_(v*(dot/den));count+=1
    result=torch.stack(projected).sum(0)
    need(torch.isfinite(result).all().item(),"COMBINED_GRADIENT")
    return result,{"norms":norms,"cosines":cos,"negative_pairs":sum(v is not None and v<0 for v in cos.values()),"comparable_pairs":sum(v is not None for v in cos.values()),"projections":count,"multipliers":scales,"sum_norm":float(torch.stack(weighted).sum(0).norm()),"merged_norm":float(result.norm())}
def metrics(exam):
    rows=exam["rows"]
    return {"direct":exam["direct"],"strict":exam["strict"],"n":len(rows),"class_recall":[sum(x["direct"]==x["label"] for x in rows if x["label"]==y)/sum(x["label"]==y for x in rows) for y in (0,1)]}
def train():
    p=a.plan();hp=a.read(a.ROOT/"harmony-plan.json")
    need(t.verified(hp) and hp["source_plan"]==p["sha256"] and hp["protocol_commit"]==PROTOCOL and hp["arms"]==list(ARMS) and hp["weights"]==list(WEIGHTS),"HARMONY_PLAN")
    torch.set_num_threads(2);base,_=n.load_checkpoint(a.PARENT,expected_sha256=a.EXPECTED)
    c=p["contract"];hold=n.tokens("runtime/corpus/holdout.txt");anchor=n.tokens(n.DEFAULT_ANCHOR);replay=n.tokens("runtime/corpus/train.txt")
    def protect(m):return [n.eval_loss(m,s,c[k]["batches"],c[k]["batch_size"],c[k]["seed"]) for k,s in (("adaptive",hold),("anchor",anchor))]
    before=protect(base);baseline=a.score(base,p["test"]);reports={}
    for arm in ARMS:
        torch.manual_seed(a.SEED);m=copy.deepcopy(base);m.train();params=[v for v in m.parameters() if v.requires_grad]
        opt=torch.optim.AdamW(params,lr=a.LR,weight_decay=.01);g=torch.Generator().manual_seed(a.SEED);rng=random.Random(a.SEED);trace=[];start=time.monotonic_ns()
        initial=[v.detach().clone() for v in params]
        for step,ids in enumerate(p["schedule"]):
            opt.zero_grad(set_to_none=True);losses=components(m,p,ids,replay,g)
            vals=[float(v.detach()) for v in losses];raw=flat_grads(losses,params);merged,diag=combine(raw,arm,rng)
            cursor=0
            for v in params:
                size=v.numel();v.grad=merged[cursor:cursor+size].reshape_as(v).clone();cursor+=size
            need(cursor==merged.numel(),"GRADIENT_LAYOUT")
            clip=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step()
            need(all(torch.isfinite(v).all().item() for v in params),"WEIGHTS")
            trace.append({"step":step,"losses":dict(zip(NAMES,vals)),"preclip_norm":clip,**diag})
        elapsed=time.monotonic_ns()-start
        delta=float(torch.stack([(x.detach()-y).square().sum() for x,y in zip(params,initial)]).sum().sqrt())
        need(delta>0 and len(trace)==a.STEPS,"NO_WEIGHT_UPDATE")
        after=protect(m);exam=a.score(m,p["test"]);gate=n.promotion_gate(candidate_loss=after[0],incumbent_loss=before[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=before[1])
        dest=a.ROOT/(arm.lower()+"-candidate.pt");n.save_checkpoint(dest,m,{"experiment":"AUTODIDACT_R2B","plan_sha256":hp["sha256"],"arm":arm,"production_authority":False})
        digest=n.sha256_file(dest);restored,_=n.load_checkpoint(dest,expected_sha256=digest);need(a.score(restored,p["test"])==exam,"RELOAD")
        reports[arm]={"steps":len(trace),"trace":trace,"elapsed_ns":elapsed,"weight_delta_l2":delta,"candidate_sha256":digest,"exam":exam,"metrics":metrics(exam),"protected_losses":after,"maat_gate":gate,"reload_exact":True,"negative_pairs":sum(x["negative_pairs"] for x in trace),"comparable_pairs":sum(x["comparable_pairs"] for x in trace),"projections":sum(x["projections"] for x in trace)}
        v=reports[arm];print("R2B_ARM",arm,json.dumps({k:v[k] for k in ("metrics","protected_losses","negative_pairs","comparable_pairs","projections","weight_delta_l2","elapsed_ns")}|{"maat":gate["promote"]}),flush=True)
    need(n.sha256_file(a.PARENT)==a.EXPECTED,"PARENT_MUTATED")
    a.put("result.json",{"schema":"janus.autodidact.r2b.result.v1","plan_sha256":hp["sha256"],"baseline":baseline,"baseline_protection":before,"arms":reports,"updates":sum(v["steps"] for v in reports.values()),"neural_donor_used":False,"independent_exam":False,"production_promotion":False,"authority":False,"gs_delta":0})
    print("R2B_RESULT",json.dumps({"sha256":a.read(a.ROOT/"result.json")["sha256"],"updates":sum(v["steps"] for v in reports.values()),"baseline":metrics(baseline),"arms":{k:{"metrics":v["metrics"],"maat":v["maat_gate"]["promote"],"negative_pairs":v["negative_pairs"],"comparable_pairs":v["comparable_pairs"],"projections":v["projections"]} for k,v in reports.items()}}),flush=True)
if __name__=="__main__":{"freeze":freeze,"train":train}[sys.argv[1]]()
