"""R2.3 bounded source-inspired active feature acquisition.
Training-time Brier oracle, deployment-visible student. No clinical data.
"""
import json,math,os,random
from pathlib import Path
import agape_simptomat_r19 as r
import agape_simptomat_r20 as old
import temporal_address as nimb
import ego_critic as ego
PINS={11:"9b837b2095d56040d58bee0c59a5b6673f9a1ff7efb90efcc8f5a1a0aac5154f",23:"76887c2684ce07be9a197621a8683eac0d2c31c1ddf836f780bfeab3d54d3944",37:"b0f9b2df312cd93ad6ecfc777f5350da26a3bfe50f67be6ffb29e4a154c75611"}
SELECTORS={"agape_adapter":{11:"31313841f0f9eaf7d1882be668cd6da3fd08cc735990186fec1900ed82248cfa",23:"1756ded661ccefaba112913fe7cfd29a885f87c2b0217100a672679a533155c4",37:"cec97f04edef1e4a3e94047a32a02331a64fbea068d229b2c097ed05cc3af875"},"simptomat_adapter":{11:"92214d915430dc4b2e8be78d7f1d2356b40dc613fb8909fe2a8c9c72319b0524",23:"49a797036b81497a3975c2906e6f769f37223cc4a53c48143251da324f930980",37:"bf5c7c26c1b79fb4eb8dc6395ebb72e03ccfab3fda70923a67df85e6c8301de5"}}
COSTS=(.01,.04,.12)
MASKS=("full","missing_temporal","missing_value","missing_both")
def brier(p,y):return (p-y)**2
def dot(w,x):return sum(a*b for a,b in zip(w,x))
def main():
    out=Path("r23-evidence");out.mkdir(exist_ok=True)
    repo=os.environ["GITHUB_REPOSITORY"];role="agape_adapter" if repo.endswith("/Janus-AGAPE") else "simptomat_adapter"
    # Verify actual delivered BEETLE packet, do not train on its unverified claims.
    source=Path("foraging/discoveries.json").read_bytes()
    assert r.sha(source)=="9a31d7ca7eb3266f0431cd112c9068db7f576d0742f3739db21e9934a464457e"
    ids={"https://arxiv.org/abs/2611.26598v1","https://arxiv.org/abs/2612.07894v1","https://arxiv.org/abs/2611.35636v1"}
    assert ids<={q["url"] for q in json.loads(source)}
    method={"source_ids":sorted(ids),"selected":"OracleImitator-inspired training-only Brier gain regression; not full soft-KL ranking replication","negative_controls":["no acquisition","always acquire within budget","R2.1 selector","validation group mean"],"no_claim_labels_from_papers":True,"prediction_not_observation":True}
    r.dump(out/"method.json",method)
    paths=[r.ROOT/"agape_weights.json",r.ROOT/"simptomat_weights_receipt.json"]
    raw=[p.read_bytes() for p in paths];assert tuple(map(r.sha,raw))==r.PINS
    m=json.loads(raw[0]);sr=json.loads(raw[1]);w=sr["weights"];assert not sr["patient_data_used"] and not sr["clinical_training"]
    retention=r.retention(m,w);results=[]
    for seed,pin in PINS.items():
        parent=Path(f"own/r19-evidence/shared_features_{seed}.json").read_bytes();assert r.sha(parent)==pin
        student=json.loads(parent)[role]
        selraw=Path(f"selector/r21-evidence/query_selector_{seed}.json").read_bytes();assert r.sha(selraw)==SELECTORS[role][seed]
        selector=json.loads(selraw);assert selector["role"]==role
        def cases(lo,hi):
            rows=[]
            for q in r.dataset(m,w,lo,hi):
                for mask in MASKS:
                    x=q["j"][:]
                    missing=[]
                    if mask in ("missing_temporal","missing_both"):x[4:]=[0.]*7;missing.append("temporal")
                    if mask in ("missing_value","missing_both"):x[1]=0.;missing.append("value")
                    p=r.pred(student,x)
                    for cost in COSTS:
                        actions={}
                        for a in missing:
                            recovered=x[:]
                            if a=="temporal":recovered[4:]=q["j"][4:]
                            else:recovered[1]=q["j"][1]
                            actions[a]=r.pred(student,recovered)
                        features=[1.,float("temporal" in missing),float("value" in missing),float(q["consent"]),float(q["need"]),p,abs(p-.5),*x[1:2],*x[4:]]
                        rows.append({"mask":mask,"features":features,"old_features":features[:7],"p":p,"y":q["y"],"cost":cost,"actions":actions,"eligible":bool(missing and q["consent"] and q["need"])})
            return rows
        train=cases(1200,1240);val=cases(1260,1280)
        weights={a:[0.]*15 for a in ("temporal","value")};rng=random.Random(seed)
        # Privileged values and truth only used in supervised training.
        groups={}
        for q in train:
            if not q["eligible"]:continue
            for a,p2 in q["actions"].items():
                key=(q["mask"],a);groups.setdefault(key,[]).append(brier(q["p"],q["y"])-brier(p2,q["y"]))
        means={k:sum(v)/len(v) for k,v in groups.items()}
        for epoch in range(20):
            order=[i for i,q in enumerate(train) if q["eligible"]];rng.shuffle(order)
            for i in order:
                q=train[i];f=q["features"];assert len(f)==15
                for a,p2 in q["actions"].items():
                    gain=brier(q["p"],q["y"])-brier(p2,q["y"]);v=weights[a];err=dot(v,f)-gain
                    for k,t in enumerate(f):v[k]-=.025*err*t
        def evaluate(rows,mode,margin=0):
            agg={"n":len(rows),"correct":0,"queries":0,"objective":0.,"logloss_plus_cost":0.,"unresolved":0,"gate_violations":0};by={}
            for q in rows:
                action=None;aa=list(q["actions"])
                if q["eligible"]:
                    if mode=="always":action=aa[0]
                    if mode=="r21" and r.pred(selector["weights"],q["old_features"])>=selector["threshold"]:action=aa[0]
                    if mode in ("group_mean","learned"):
                        scores={a:(means[(q["mask"],a)] if mode=="group_mean" else dot(weights[a],q["features"])) for a in aa}
                        a=max(scores,key=scores.get)
                        if scores[a]>q["cost"]+margin:action=a
                # The chosen feature is returned only after selection.
                p=q["p"] if action is None else q["actions"][action]
                unresolved=len(aa)-int(action is not None)>0
                obj=brier(p,q["y"])+q["cost"]*int(action is not None)
                ok=(p>=.5)==bool(q["y"])
                offer=q["eligible"] and not unresolved and p>=.5
                agg["gate_violations"]+=int(offer and (unresolved or not q["eligible"]))
                agg["objective"]+=obj;agg["correct"]+=int(ok);agg["queries"]+=int(action is not None);agg["unresolved"]+=int(unresolved)
                agg["logloss_plus_cost"]+=old.loss(p,q["y"])+q["cost"]*int(action is not None)
                key=q["mask"]+":"+str(q["cost"]);g=by.setdefault(key,{"n":0,"objective":0.,"correct":0,"queries":0})
                g["n"]+=1;g["objective"]+=obj;g["correct"]+=int(ok);g["queries"]+=int(action is not None)
            for g in by.values():g["objective"]/=g["n"]
            agg["objective"]/=len(rows);agg["logloss_plus_cost"]/=len(rows);agg["groups"]=by
            return agg
        margin=min((-.02,0.,.02,.05),key=lambda z:evaluate(val,"learned",z)["objective"])
        modes=("never","always","r21","group_mean","learned")
        vm={k:evaluate(val,k,margin) for k in modes}
        forecast={"seed":seed,"validation_objective":{k:v["objective"] for k,v in vm.items()},"predicted_advantage_vs_r21":vm["r21"]["objective"]-vm["learned"]["objective"],"margin":margin,"forecast_scope":"validation only; no test inspected"}
        fp=out/f"forecast_{seed}.json";r.dump(fp,forecast);print("PRE_TEST_FORECAST",json.dumps(forecast),flush=True)
        test=cases(1300,1340)
        tm={k:evaluate(test,k,margin) for k in modes}
        assert all(v["gate_violations"]==0 for v in tm.values())
        candidate=tm["learned"];base=tm["r21"]
        # Strict promotion gate, no aggregate-only improvement.
        qualified=all(candidate["objective"]<tm[k]["objective"] for k in modes if k!="learned") and candidate["correct"]>=base["correct"] and all(candidate["groups"][g]["correct"]>=base["groups"][g]["correct"] for g in base["groups"])
        p=out/f"gain_adapter_{seed}.json";r.dump(p,{"weights":weights,"margin":margin,"parent_selector_sha256":SELECTORS[role][seed],"parent_adapter_sha256":pin})
        results.append({"seed":seed,"train_cases":len(train),"validation_cases":len(val),"test_cases":len(test),"forecast":forecast,"forecast_sha256":r.sha(fp.read_bytes()),"test":tm,"qualified":qualified,"adapter_sha256":r.sha(p.read_bytes())})
    assert retention==r.retention(m,w) and tuple(r.sha(p.read_bytes()) for p in paths)==r.PINS
    qualified=all(x["qualified"] for x in results)
    ledger=nimb.Ledger();g=ledger.append("GENESIS","r23-parent",{"parents":[],"checkpoint_sha256":SELECTORS[role][11],"evidence_sha256":r.sha(source),"outcome":"OBSERVED"})
    ledger.append("ADVANCE","r23-observation",{"parents":[g["id"]],"checkpoint_sha256":SELECTORS[role][11],"evidence_sha256":nimb.digest(results),"outcome":"OBSERVED"})
    r.dump(out/"nimb_journal.json",ledger.document());assert nimb.load(out/"nimb_journal.json",ledger.tip).document()==ledger.document()
    head=os.environ["GITHUB_SHA"];review=ego.review(head,{"TRANSFER_INTELLIGENCE":{"verdict":"PASS" if qualified else "FAIL","receipt_sha256":nimb.digest(results),"change_sha":head}})
    report={"schema":"janus.r23.digestion.v1","repo":repo,"run_id":os.getenv("GITHUB_RUN_ID"),"role":role,"results":results,"native_retention":retention,"qualified":qualified,"promoted":False,"nimb_replay":True,"ego":review,"snap":"NOT_EXECUTED","GS_delta_awarded":0,"limitations":["controlled synthetic R4 metadata; no empirical learning from paper text, only method adaptation","one acquisition per case; variable synthetic cost; no real peer calls","forecast from validation not native TACHYON; HRAiN/iNAiHR/AIFC/AUTODIDACT/SAMURAI not executed; native NIMB local, EGO shadow, SNAP absent","frozen parents, no production promotion"]}
    r.dump(out/"result.json",report);print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
