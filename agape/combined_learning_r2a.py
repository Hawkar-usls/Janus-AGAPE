"""Matched research-only combined acquisition on original JANUS parent."""
import copy,gc,json,math,os,random,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as n
from janus_model.model import ByteTokenizer as B
from tools import temporal_transduction_r311p as h
ROOT=Path("runtime/autodidact-r2a")
PARENT=h.PARENT
EXPECTED="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
SOURCE="21b07aba6c8906cf81d7e8e7a2e75655c76f54b6"
DONORS=[("HuggingFaceTB/SmolLM2-360M-Instruct","c15f933c73438218a2bc078446c513173cc4f06a"),("Qwen/Qwen2.5-1.5B-Instruct","775b11afaf83e0dc75bd5abaf90133e47b3ec082")]
SEED=1337
STEPS=8
LR=.000015
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def put(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/name).open("xb") as f:f.write(t.canonical(t.seal(obj))+b"\n")
def scope():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-AGAPE" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    need(n.sha256_file(PARENT)==EXPECTED==read("janus_model/state/JANUS_MODEL_STATE.json")["checkpoint_sha256"],"PARENT")
def question(q):return q["prompts"][0].split(" A=yes B=no.")[0]+"\nJANUS:"
def reason(q):return "Rule: loss <= maximum. "+("Within limit." if q["expected_within_limit"] else "Outside limit.")
def label(q):return 0 if q["expected_within_limit"] else 1
def seq(model,prefix,suffix):
    need(len(prefix)>0 and len(suffix)>0,"TOKENS")
    x=torch.tensor([prefix+suffix],dtype=torch.long)
    out=model(x);logits=out[0] if isinstance(out,tuple) else out.logits
    lp=logits[0,len(prefix)-1:len(prefix)+len(suffix)-1].float().log_softmax(-1)
    return lp.gather(1,torch.tensor(suffix).view(-1,1)).sum()
def native_seq(model,prompt,answer):
    a=B.encode(prompt,bos=True);b=B.encode(answer)
    need(len(a)+len(b)<=model.config.context_length,"CONTEXT")
    return seq(model,a,b)
def pair(model,prompt,answers):
    return torch.stack([native_seq(model,prompt,a) for a in answers])
def predict(logits):
    x=logits.detach().tolist()
    return 0 if x[0]>x[1] else 1 if x[1]>x[0] else -1
def score(model,rows):
    model.eval();out=[]
    with torch.inference_mode():
        for q in rows:
            direct=predict(pair(model,question(q),[" yes"," no"]))
            ab=[predict(pair(model,p,[" A"," B"])) for p in q["prompts"]]
            y=label(q)
            out.append({"id":q["id"],"label":y,"direct":direct,"orders":ab,"strict":ab==[y,1-y]})
    return {"n":len(out),"direct":sum(x["direct"]==x["label"] for x in out),"strict":sum(x["strict"] for x in out),"rows":out}
def freeze():
    scope();torch.set_num_threads(2)
    s=read(h.STATE);need(s["seal"]==t.digest({k:v for k,v in s.items() if k!="seal"}),"STATE")
    events={e["run"]:e for e in s["history"]}
    train,tr=h.tasks(h.TRAIN_IDS,events);test,te=h.tasks(h.TEST_IDS,events)
    need(not set(h.TRAIN_IDS)&set(h.TEST_IDS) and len(train)==20 and len(test)==26,"SPLIT")
    need(not {p for q in train for p in q["prompts"]}&{p for q in test for p in q["prompts"]},"PROMPT_OVERLAP")
    contract=n.contract_identity(n.DEFAULT_ANCHOR)
    manifest=read("runtime/corpus/corpus_manifest.json")
    need(manifest["evaluation_contract_sha256"]==contract["contract_sha256"] and manifest["anchor_is_training_source"] is False,"PROTECTION")
    base,_=n.load_checkpoint(PARENT,expected_sha256=EXPECTED)
    own=score(base,train)
    errors=[i for i,x in enumerate(own["rows"]) if x["direct"]!=x["label"] or not x["strict"]]
    rng=random.Random(SEED);pool=errors+list(range(len(train)))
    schedule=[rng.sample(pool,4) for _ in range(STEPS)]
    put("plan.json",{"schema":"janus.autodidact.r2a.plan.v1","run":os.environ["GITHUB_RUN_ID"],"source":SOURCE,"parent":EXPECTED,"train":train,"test":test,"train_refs":tr,"test_refs":te,"parent_train":own,"error_indices":errors,"schedule":schedule,"donors":DONORS,"steps":STEPS,"lr":LR,"seed":SEED,"contract":contract,"hashes":{str(x):n.sha256_file(x) for x in ["runtime/corpus/train.txt","runtime/corpus/holdout.txt","runtime/corpus/corpus_manifest.json",n.DEFAULT_ANCHOR]},"authority":False,"scope":"historical diagnostic; not independent acquisition"})
    print("R2A_FROZEN",read(ROOT/"plan.json")["sha256"],flush=True)
def plan():
    scope();p=read(ROOT/"plan.json")
    need(t.verified(p) and p["run"]==os.environ["GITHUB_RUN_ID"] and p["parent"]==EXPECTED and p["steps"]==STEPS and p["lr"]==LR and p["donors"]==[list(x) for x in DONORS],"PLAN")
    need(all(n.sha256_file(k)==v for k,v in p["hashes"].items()),"BYTES")
    return p
def qualify():
    from transformers import AutoTokenizer,AutoModelForCausalLM
    p=plan();torch.set_num_threads(4);results=[];chosen=None
    for name,rev in DONORS:
        tok=model=None
        try:
            tok=AutoTokenizer.from_pretrained(name,revision=rev,trust_remote_code=False)
            model=AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.float32,trust_remote_code=False,use_safetensors=True).eval()
            need(getattr(model.config,"_commit_hash",None)==rev,"REVISION")
            def probs(prompt,answers):
                prefix=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True)
                with torch.inference_mode():
                    z=torch.stack([seq(model,prefix,tok.encode(a,add_special_tokens=False)) for a in answers])
                need(torch.isfinite(z).all().item(),"LOGITS")
                return z.softmax(0).tolist()
            rows=[]
            for q in p["train"]:
                direct=probs(question(q).removesuffix("\nJANUS:")+" Reply yes or no.",["yes","no"])
                ab=[probs(x.removesuffix("\nJANUS:")+" Reply A or B.",["A","B"]) for x in q["prompts"]]
                y=label(q);guess=lambda a:0 if a[0]>a[1] else 1 if a[1]>a[0] else -1
                rows.append({"id":q["id"],"label":y,"prob":direct,"correct":guess(direct)==y,"strict":[guess(a) for a in ab]==[y,1-y]})
            recall=[sum(x["correct"] for x in rows if x["label"]==y)/sum(x["label"]==y for x in rows) for y in (0,1)]
            correct=sum(x["correct"] for x in rows);strict=sum(x["strict"] for x in rows);majority=max(sum(x["label"]==y for x in rows) for y in (0,1))
            ok=min(recall)>=.6 and correct>majority and strict>=14
            result={"model":name,"revision":rev,"qualified":ok,"correct":correct,"strict":strict,"recall":recall,"majority":majority,"rows":rows}
            results.append(result)
            if ok and chosen is None:chosen=result
        except (OSError,ValueError,RuntimeError) as exc:
            results.append({"model":name,"revision":rev,"qualified":False,"error_type":type(exc).__name__,"error":str(exc)[:500]})
        finally:
            del model,tok;gc.collect()
    put("teachers.json",{"schema":"janus.autodidact.r2a.teachers.v1","plan_sha256":p["sha256"],"results":results,"chosen":chosen,"authority":False})
    print("R2A_TEACHERS",json.dumps([{k:v for k,v in r.items() if k!="rows"} for r in results]),flush=True)
def train():
    p=plan();teachers=read(ROOT/"teachers.json")
    need(t.verified(teachers) and teachers["plan_sha256"]==p["sha256"],"TEACHERS")
    torch.set_num_threads(2);base,_=n.load_checkpoint(PARENT,expected_sha256=EXPECTED)
    contract=p["contract"];hold=n.tokens("runtime/corpus/holdout.txt");anchor=n.tokens(n.DEFAULT_ANCHOR);replay=n.tokens("runtime/corpus/train.txt")
    def protect(model):return [n.eval_loss(model,s,contract[k]["batches"],contract[k]["batch_size"],contract[k]["seed"]) for k,s in (("adaptive",hold),("anchor",anchor))]
    before=protect(base);baseline=score(base,p["test"])
    chosen=teachers["chosen"];arms=["OWN","COMBINED_RULE"]+(["COMBINED_DONOR"] if chosen else [])
    teacher_rows={x["id"]:x for x in chosen["rows"]} if chosen else {}
    reports={}
    for arm in arms:
        torch.manual_seed(SEED);model=copy.deepcopy(base);model.train();opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01);g=torch.Generator().manual_seed(SEED);trace=[]
        for ids in p["schedule"]:
            opt.zero_grad();terms=[]
            for i in ids:
                q=p["train"][i];y=label(q);target=torch.tensor([y])
                direct=pair(model,question(q),[" yes"," no"])
                a,b=[pair(model,x,[" A"," B"]) for x in q["prompts"]]
                answer=(F.cross_entropy(direct.view(1,2),target)+F.cross_entropy(a.view(1,2),target)+F.cross_entropy(b.view(1,2),torch.tensor([1-y])))/3
                loss=answer
                if arm!="OWN":
                    rr=B.encode(reason(q));explanation=-native_seq(model,question(q)," "+reason(q))/len(rr)
                    consistency=(a.log_softmax(0)[0]-b.log_softmax(0)[1]).square()+(a.log_softmax(0)[1]-b.log_softmax(0)[0]).square()
                    loss=loss+.2*explanation+.1*consistency
                    row=teacher_rows.get(q["id"])
                    if arm=="COMBINED_DONOR" and row and row["correct"] and row["strict"]:
                        loss=loss+.25*F.kl_div(direct.log_softmax(0),torch.tensor(row["prob"]),reduction="sum")
                terms.append(loss)
            x,y=n.batch_from(replay,2,model.config.context_length,g)
            _,old_loss=model(x,y);loss=torch.stack(terms).mean()+.1*old_loss
            need(torch.isfinite(loss).item(),"LOSS");loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            need(all(torch.isfinite(v).all().item() for v in model.parameters()),"WEIGHTS");trace.append(float(loss.detach()))
        after=protect(model);exam=score(model,p["test"]);gate=n.promotion_gate(candidate_loss=after[0],incumbent_loss=before[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=before[1])
        dest=ROOT/(arm.lower()+"-candidate.pt");n.save_checkpoint(dest,model,{"experiment":"AUTODIDACT_R2A","plan_sha256":p["sha256"],"arm":arm,"production_authority":False})
        digest=n.sha256_file(dest);restored,_=n.load_checkpoint(dest,expected_sha256=digest);need(score(restored,p["test"])==exam,"RELOAD_EXAM")
        reports[arm]={"steps":len(trace),"losses":trace,"candidate_sha256":digest,"exam":exam,"protected_losses":after,"maat_gate":gate,"reload_exact":True}
        print("R2A_ARM",arm,exam["direct"],exam["strict"],gate["promote"],flush=True)
    need(n.sha256_file(PARENT)==EXPECTED,"PARENT_MUTATED")
    put("result.json",{"schema":"janus.autodidact.r2a.result.v1","plan_sha256":p["sha256"],"teacher_sha256":teachers["sha256"],"baseline":baseline,"baseline_protection":before,"arms":reports,"updates":sum(x["steps"] for x in reports.values()),"neural_donor_used":chosen is not None,"independent_exam":False,"production_promotion":False,"authority":False,"gs_delta":0})
    print("R2A_RESULT",json.dumps({"updates":sum(x["steps"] for x in reports.values()),"baseline":{k:baseline[k] for k in ("direct","strict")},"arms":{k:{"direct":v["exam"]["direct"],"strict":v["exam"]["strict"],"maat":v["maat_gate"]["promote"]} for k,v in reports.items()},"neural_donor_used":chosen is not None}),flush=True)
if __name__=="__main__":{"freeze":freeze,"qualify":qualify,"train":train}[sys.argv[1]]()
