"""AUTODIDACT R2: qualify the existing real Qwen donor on historical native tasks.
No training, external API, production authority or independent skill claim.
"""
import json,math,os,sys
from pathlib import Path
from janus_model.extensions import temporal_address as t
from tools import temporal_transduction_r311p as prior
from tools import essence_v46_oracle_descendant as donor
from janus_model import train_registry as native
from janus_model.model import ByteTokenizer

ROOT=Path("runtime/autodidact-r2")
PARENT=Path("janus_model/checkpoints/promoted.pt")
EXPECTED="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
SOURCE="2ad2151c26ed12bd5b58ed36fd03bc83fe808769"
PROTOCOL="https://github.com/Hawkar-usls/janus-meta-registry/blob/946c85a41f857d9d29705dc76291726e44e6afe6/data/JANUS-AUTODIDACT-R2-LEARNING-TO-LEARN-PROTOCOL-2026-12-13.json"

def need(ok,why):
    if not ok:raise ValueError(why)

def read(p):return json.loads(Path(p).read_bytes())
def write(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/name).open("xb") as f:f.write(t.canonical(t.seal(obj))+b"\n")

def scope():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-AGAPE" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    need(native.sha256_file(PARENT)==EXPECTED==read("janus_model/state/JANUS_MODEL_STATE.json")["checkpoint_sha256"],"PARENT")

def freeze():
    scope()
    state=read(prior.STATE)
    need(state["seal"]==t.digest({k:v for k,v in state.items() if k!="seal"}),"STATE")
    events={e["run"]:e for e in state["history"]}
    rows,refs=prior.tasks(prior.TRAIN_IDS,events)
    need(len(refs)==10 and len(rows)==20 and {x["expected_within_limit"] for x in rows}=={True,False},"COHORT")
    need(all(len(ByteTokenizer.encode(p,bos=True))+2<=128 for q in rows for p in q["prompts"]),"CONTEXT")
    write("plan.json",{"schema":"janus.autodidact.r2.donor.plan.v1","protocol":PROTOCOL,"run":os.environ["GITHUB_RUN_ID"],"source_commit":SOURCE,"parent":EXPECTED,"state_seal":state["seal"],"teacher_model":donor.MODEL,"teacher_revision":donor.REVISION,"sources":refs,"tasks":rows,"answers":[" A"," B"],"threshold_strict":0.7,"threshold_class_recall":0.5,"scope":"historical training roots only; no independent exam; no optimizer","authority":False})
    print("AUTODIDACT_R2_FROZEN",read(ROOT/"plan.json")["sha256"],flush=True)

def likelihood(model,prefix,suffix):
    import torch
    need(len(prefix)>0 and len(suffix)>0,"TOKENS")
    ids=torch.tensor([prefix+suffix],dtype=torch.long)
    with torch.inference_mode():
        out=model(ids)
        logits=out[0] if isinstance(out,tuple) else out.logits
        logp=logits[0,len(prefix)-1:len(prefix)+len(suffix)-1].float().log_softmax(-1)
        value=float(logp.gather(1,torch.tensor(suffix,dtype=torch.long).view(-1,1)).sum())
    need(math.isfinite(value),"NONFINITE")
    return value

def measure(rows,scorer):
    records=[]
    for q in rows:
        margins=[];predictions=[]
        for prompt in q["prompts"]:
            a,b=scorer(prompt)
            margin=a-b
            need(math.isfinite(margin),"NONFINITE_MARGIN")
            margins.append(margin)
            predictions.append("A" if margin>0 else "B" if margin<0 else None)
        # first order A=yes, second B=yes. Semantic log-odds averaged
        # with no label access. Normalized distribution on shared meanings.
        odds=(margins[0]-margins[1])/2
        yes=1/(1+math.exp(-max(-60,min(60,odds))))
        records.append({"id":q["id"],"raw_margins":margins,"predictions":predictions,"semantic_yes_probability":yes,"strict_correct":predictions==q["answers"],"semantic_correct":(odds>0)==q["expected_within_limit"] if odds!=0 else False,"expected_within_limit":q["expected_within_limit"]})
    return records

def summary(rows):
    n=len(rows)
    recalls={str(y):sum(x["semantic_correct"] for x in rows if x["expected_within_limit"] is y)/sum(x["expected_within_limit"] is y for x in rows) for y in (True,False)}
    return {"tasks":n,"strict_correct":sum(x["strict_correct"] for x in rows),"semantic_correct":sum(x["semantic_correct"] for x in rows),"class_recall":recalls,"always_A":sum(x["predictions"]==["A","A"] for x in rows),"majority_baseline":max(sum(x["expected_within_limit"] for x in rows),sum(not x["expected_within_limit"] for x in rows))}

def qualify():
    import torch
    scope()
    p=read(ROOT/"plan.json")
    need(t.verified(p) and p["authority"] is False and p["run"]==os.environ["GITHUB_RUN_ID"] and p["parent"]==EXPECTED and p["source_commit"]==SOURCE and p["teacher_revision"]==donor.REVISION and p["teacher_model"]==donor.MODEL and p["threshold_strict"]==.7 and p["threshold_class_recall"]==.5 and p["answers"]==[" A"," B"],"PLAN")
    state=read(prior.STATE)
    need(p["state_seal"]==state["seal"]==t.digest({k:v for k,v in state.items() if k!="seal"}),"STATE")
    rows,refs=prior.tasks(prior.TRAIN_IDS,{e["run"]:e for e in state["history"]})
    need(rows==p["tasks"] and refs==p["sources"],"SOURCE_CHANGED")
    torch.set_num_threads(2)
    student,_=native.load_checkpoint(PARENT,expected_sha256=EXPECTED)
    student.eval()
    def student_score(prompt):
        prefix=ByteTokenizer.encode(prompt,bos=True)
        return [likelihood(student,prefix,ByteTokenizer.encode(a)) for a in p["answers"]]
    own=measure(rows,student_score)
    del student
    tokenizer,teacher=donor.tokenizer_and_base({})
    teacher.eval()
    def teacher_score(prompt):
        prefix=tokenizer.apply_chat_template([{"role":"user","content":prompt.removesuffix("\nJANUS:")+" Reply only A or B."}],tokenize=True,add_generation_prompt=True)
        return [likelihood(teacher,prefix,tokenizer.encode(a,add_special_tokens=False)) for a in p["answers"]]
    taught=measure(rows,teacher_score)
    a,b=summary(own),summary(taught)
    qualified=b["strict_correct"]/b["tasks"]>=p["threshold_strict"] and min(b["class_recall"].values())>=p["threshold_class_recall"] and b["semantic_correct"]>b["majority_baseline"]
    need(native.sha256_file(PARENT)==EXPECTED,"PARENT_MUTATION")
    write("observation.json",{"schema":"janus.autodidact.r2.donor.observation.v1","plan_sha256":p["sha256"],"run":p["run"],"parent":EXPECTED,"teacher_model":donor.MODEL,"teacher_revision":donor.REVISION,"status":"TEACHER_DIAGNOSTIC_QUALIFIED__INDEPENDENT_ADMISSION_HOLD" if qualified else "HOLD_TEACHER_QUALITY","teacher_qualified":qualified,"student":a,"teacher":b,"student_rows":own,"teacher_rows":taught,"forward_passes":len(rows)*2*2*2,"gradient_updates":0,"paid_provider_calls":0,"independent_exam":False,"training_admitted":False,"production_promotion":False,"authority":False,"complete_cycles_credited":0,"gs_delta":0})
    print("AUTODIDACT_R2_RESULT",json.dumps({"student":a,"teacher":b,"qualified":qualified,"sha256":read(ROOT/"observation.json")["sha256"]},sort_keys=True),flush=True)

if __name__=="__main__":{"freeze":freeze,"qualify":qualify}[sys.argv[1]]()
