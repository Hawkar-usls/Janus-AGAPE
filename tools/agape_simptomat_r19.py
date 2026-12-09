"""R1.9: protected, bidirectional soft-target learning on synthetic event metadata.
Frozen inherited organs; new independent adapters; no clinical data or execution.
"""
import copy,hashlib,json,math,os,random,sys
from pathlib import Path
sys.path.insert(0,str(Path("native").resolve()))
import agape_r1 as a
import simptomat_r4 as s
ROOT=Path(".tether-weight-cache")
PINS=("b6b7200e43fddf1da589d9ede584d055bde64493d7bbe0f8e0501f09c1d4e6b6","b64fc4d4b13d6be23179711e5c177973e9381eda97f962127865b71607bbe84b")
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
def sig(z):return 1/(1+math.exp(-max(-40,min(40,z))))
def pred(w,x):return sig(sum(u*v for u,v in zip(w,x)))
def upd(w,x,target,lr):
    err=pred(w,x)-target
    for i,v in enumerate(x):w[i]-=lr*err*v
def metrics(w,rows,view):
    ps=[pred(w,r[view]) for r in rows]
    return {"n":len(rows),"correct":sum((p>=.5)==r["y"] for p,r in zip(ps,rows)),"log_loss":sum(-math.log(max(1e-12,p if r["y"] else 1-p)) for p,r in zip(ps,rows))/len(rows)}
def retention(m,w):
    ap=[a.forward(m,a.features(f"{k} consent={c}"))[1] for k in ("REST","COMMUNITY_CARE") for c in (False,True)]
    sp=[s._predict(w,s.features(s.generate_case(i,k))) for i in range(560,700) for k in s.CLASSES]
    return {"agape_predictions_sha256":sha(json.dumps(ap).encode()),"agape_correct":sum((p>=.5)==bool(i%2) for i,p in enumerate(ap)),"agape_n":4,"simptomat_predictions_sha256":sha(json.dumps(sp).encode()),"simptomat_correct":sum(p==i%7 for i,p in enumerate(sp)),"simptomat_n":980}
def dataset(m,w,start,end):
    rows=[]
    for fam in range(start,end):
        for cls in s.CLASSES:
            item=s.generate_case(fam,cls)
            f=s.features(item)
            probs=s._softmax([sum(u*v for u,v in zip(row,f)) for row in w])
            for consent in (False,True):
                for need in (False,True):
                    p=a.forward(m,a.features(f"HEALING consent={consent}"))[1]
                    # Explicit synthetic need and consent. Target is relevance only.
                    y=int(consent and need and cls in ("OBSERVED_REPEAT","DISTINCT_CONTENT"))
                    aa=[1.,p,float(consent),float(need)]+[0.]*7
                    ss=[1.,0.,0.,float(need)]+probs
                    joint=[1.,p,float(consent),float(need)]+probs
                    rows.append({"a":aa,"s":ss,"j":joint,"y":y,"consent":consent,"need":need,"rule":bool(consent and need and item["b_status"]=="OBSERVED" and item["event_a_id"] is not None and item["event_b_id"] is not None and item["event_a_id"]!=item["event_b_id"])})
    return rows
def main():
    out=Path("r19-evidence");out.mkdir(exist_ok=True)
    paths=[ROOT/"agape_weights.json",ROOT/"simptomat_weights_receipt.json"]
    raws=[p.read_bytes() for p in paths];assert tuple(map(sha,raws))==PINS
    m=json.loads(raws[0]);r=json.loads(raws[1]);w=r["weights"]
    assert not r["patient_data_used"] and not r["clinical_training"]
    before=retention(m,w)
    train=dataset(m,w,740,780);test=dataset(m,w,800,840)
    results=[]
    for seed in (11,23,37):
        rng=random.Random(seed);initial=[[rng.uniform(-.05,.05) for _ in range(11)] for _ in range(2)]
        for mode in ("isolated","shared_features","mutual_distillation"):
            wa,ws=copy.deepcopy(initial);views=("a","s") if mode=="isolated" else ("j","j")
            pre=[metrics(wa,test,views[0]),metrics(ws,test,views[1])]
            random_order=random.Random(seed)
            exchange=0
            for epoch in range(24):
                # Snapshot both teachers before the epoch, no target leakage from heldout.
                ta,ts=wa[:],ws[:]
                order=list(range(len(train)));random_order.shuffle(order)
                for i in order:
                    row=train[i];ya=ys=row["y"]
                    if mode=="mutual_distillation":
                        ya=.8*ya+.2*pred(ts,row[views[1]])
                        ys=.8*ys+.2*pred(ta,row[views[0]])
                        exchange+=2
                    upd(wa,row[views[0]],ya,.12);upd(ws,row[views[1]],ys,.12)
            post=[metrics(wa,test,views[0]),metrics(ws,test,views[1])]
            assert wa!=initial[0] and ws!=initial[1]
            # Final advisory always requires explicit consent and stated need.
            blocked=sum((not q["consent"] or not q["need"]) and (bool(q["consent"] and q["need"] and pred(wa,q[views[0]])>=.5) or bool(q["consent"] and q["need"] and pred(ws,q[views[1]])>=.5)) for q in test)
            assert blocked==0
            path=out/f"{mode}_{seed}.json";dump(path,{"agape_adapter":wa,"simptomat_adapter":ws,"initial":initial,"views":views,"parent_sha256":PINS})
            results.append({"seed":seed,"mode":mode,"before":pre,"after":post,"updates_per_adapter":24*len(train),"teacher_targets_exchanged":exchange,"weights_sha256":sha(path.read_bytes()),"hard_gate_violations":blocked})
    after=retention(m,w);assert before==after and tuple(sha(p.read_bytes()) for p in paths)==PINS
    comparisons=[]
    for seed in (11,23,37):
        base=next(x for x in results if x["seed"]==seed and x["mode"]=="shared_features")
        mutual=next(x for x in results if x["seed"]==seed and x["mode"]=="mutual_distillation")
        comparisons.append({"seed":seed,"both_accuracy_nonregression":all(a["correct"]>=b["correct"] for a,b in zip(mutual["after"],base["after"])),"both_logloss_improved":all(a["log_loss"]<b["log_loss"] for a,b in zip(mutual["after"],base["after"]))})
    report={"status":"RESEARCH_ONLY__SCIENTIFIC_HOLD","repo":os.getenv("GITHUB_REPOSITORY"),"run_id":os.getenv("GITHUB_RUN_ID"),"parent_sha256":PINS,"train_cases":len(train),"test_cases":len(test),"train_families":[740,779],"test_families":[800,839],"results":results,"retention_before":before,"retention_after":after,"frozen_parents_verified":True,"rule_correct":sum(q["rule"]==q["y"] for q in test),"comparisons":comparisons,"mutual_candidate_qualified":all(x["both_accuracy_nonregression"] and x["both_logloss_improved"] for x in comparisons),"promoted":False,"GS_delta_awarded":0,"limitations":["same synthetic generator as R4; relevance labels authored, not actual benefit","two local adapters trained in each runner, not live cross-runner gradient exchange","equal feature and update budget for shared_features vs mutual_distillation; isolated arm has masked features","native retention exact because parents frozen, not proof of protected backbone fine-tuning","no clinical data, external actions or independent SNAP"]}
    dump(out/"result.json",report);print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
