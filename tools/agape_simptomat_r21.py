"""R2.1 complementary information acquisition, no clinical data or execution.
Original BEETLE triage on real delivered packet; controlled R4 metadata experiment separate.
"""
import json,math,os,random
from pathlib import Path
import agape_simptomat_r19 as r
import agape_simptomat_r20 as prior
import beetle_runtime_consumer as beetle
import temporal_address as nimb
import ego_critic as ego
PINS={11:"9b837b2095d56040d58bee0c59a5b6673f9a1ff7efb90efcc8f5a1a0aac5154f",23:"76887c2684ce07be9a197621a8683eac0d2c31c1ddf836f780bfeab3d54d3944",37:"b0f9b2df312cd93ad6ecfc777f5350da26a3bfe50f67be6ffb29e4a154c75611"}
COST=.04
def main():
    out=Path("r21-evidence");out.mkdir(exist_ok=True)
    repo=os.environ["GITHUB_REPOSITORY"];role="agape_adapter" if repo.endswith("/Janus-AGAPE") else "simptomat_adapter";peer="simptomat_adapter" if role=="agape_adapter" else "agape_adapter"
    raw=Path("native/beetle_batch.json").read_bytes();ack=json.loads(Path("native/beetle_ack.json").read_bytes())
    assert r.sha(raw)==ack["sha256"]
    packet=json.loads(raw)
    triage=beetle.triage(packet,{"batch_id":ack["batch_id"],"sequence":ack["last_sequence"],"sha256":ack["sha256"]},r.sha(Path("native/beetle_runtime_consumer.py").read_bytes()))
    assert not triage["capabilities"]["is_verified_evidence"] and not triage["capabilities"]["is_direct_gradient_signal"]
    r.dump(out/"beetle_triage.json",triage)
    paths=[r.ROOT/"agape_weights.json",r.ROOT/"simptomat_weights_receipt.json"]
    raws=[p.read_bytes() for p in paths];assert tuple(map(r.sha,raws))==r.PINS
    m=json.loads(raws[0]);sr=json.loads(raws[1]);w=sr["weights"];assert not sr["patient_data_used"] and not sr["clinical_training"]
    retention=r.retention(m,w)
    results=[]
    for seed,pin in PINS.items():
        local=Path(f"own/r19-evidence/shared_features_{seed}.json").read_bytes();remote=Path(f"peer/r19-evidence/shared_features_{seed}.json").read_bytes()
        assert r.sha(local)==r.sha(remote)==pin
        student=json.loads(local)[role];teacher=json.loads(remote)[peer]
        def cases(lo,hi):
            rows=[]
            for q in r.dataset(m,w,lo,hi):
                for mask in ("full","missing_temporal","missing_value"):
                    x=q["j"][:]
                    if mask=="missing_temporal":x[4:]=[0.]*7
                    if mask=="missing_value":x[1]=0.
                    p=r.pred(student,x);eligible=mask!="full" and q["consent"] and q["need"]
                    # Peer provides only the missing feature; no target label delivered.
                    recovered=x[:]
                    if mask=="missing_temporal":recovered[4:]=q["j"][4:]
                    if mask=="missing_value":recovered[1]=q["j"][1]
                    p2=r.pred(student,recovered);peer_p=r.pred(teacher,recovered)
                    f=[1.,float(mask=="missing_temporal"),float(mask=="missing_value"),float(q["consent"]),float(q["need"]),p,abs(p-.5)]
                    gain=prior.loss(p,q["y"])-prior.loss(p2,q["y"])-COST
                    rows.append({"mask":mask,"eligible":eligible,"features":f,"y":q["y"],"p":p,"p2":p2,"teacher_p":peer_p,"gain":gain,"consent":q["consent"],"need":q["need"]})
            return rows
        train=cases(1000,1040);val=cases(1060,1080);test=cases(1100,1140)
        # Learn whether asking is worthwhile; training targets are counterfactual
        # paired loss gains from controlled metadata, never BEETLE discovery labels.
        weights=[0.]*7;rng=random.Random(seed)
        for epoch in range(24):
            order=[i for i,q in enumerate(train) if q["eligible"]];rng.shuffle(order)
            for i in order:
                q=train[i];r.upd(weights,q["features"],float(q["gain"]>0),.08)
        def evaluate(rows,mode,threshold=.5):
            rng=random.Random(seed);total=correct=queries=blocked=holds=0;groups={}
            for q in rows:
                ask=q["eligible"] and (mode=="always" or mode=="random" and rng.random()<.5 or mode=="learned" and r.pred(weights,q["features"])>=threshold or mode=="mask_rule" and q["mask"]=="missing_temporal")
                p=q["p2"] if ask else q["p"];queries+=int(ask)
                # An unresolved missing feature is never authority to act.
                offer=q["consent"] and q["need"] and (q["mask"]=="full" or ask) and p>=.5
                blocked+=int(offer and (not q["consent"] or not q["need"] or q["mask"]!="full" and not ask))
                holds+=int(q["eligible"] and not ask)
                correct+=int((p>=.5)==bool(q["y"]));total+=prior.loss(p,q["y"])+COST*int(ask)
                g=groups.setdefault(q["mask"],{"n":0,"queries":0,"correct":0});g["n"]+=1;g["queries"]+=int(ask);g["correct"]+=int((p>=.5)==bool(q["y"]))
            return {"n":len(rows),"correct":correct,"queries":queries,"objective":total/len(rows),"holds":holds,"gate_violations":blocked,"groups":groups}
        # Threshold selected on separate validation only, frozen before test.
        threshold=min((.1,.25,.5,.75,.9),key=lambda t:evaluate(val,"learned",t)["objective"])
        metrics={mode:evaluate(test,mode,threshold) for mode in ("never","always","random","mask_rule","learned")}
        assert all(x["gate_violations"]==0 for x in metrics.values())
        model=out/f"query_selector_{seed}.json";r.dump(model,{"seed":seed,"weights":weights,"threshold":threshold,"parent_sha256":pin,"role":role})
        results.append({"seed":seed,"threshold":threshold,"weights_sha256":r.sha(model.read_bytes()),"metrics":metrics,"train_cases":len(train),"validation_cases":len(val),"test_cases":len(test)})
    assert retention==r.retention(m,w) and tuple(r.sha(p.read_bytes()) for p in paths)==r.PINS
    qualified=all(x["metrics"]["learned"]["objective"]<x["metrics"]["never"]["objective"] and x["metrics"]["learned"]["objective"]<x["metrics"]["always"]["objective"] and x["metrics"]["learned"]["objective"]<x["metrics"]["mask_rule"]["objective"] for x in results)
    evidence={"results":results,"beetle_batch":ack["batch_id"],"beetle_sha256":ack["sha256"]}
    ledger=nimb.Ledger();g=ledger.append("GENESIS","r21-parent",{"parents":[],"checkpoint_sha256":PINS[11],"evidence_sha256":ack["sha256"],"outcome":"OBSERVED"})
    ledger.append("ADVANCE","r21-observation",{"parents":[g["id"]],"checkpoint_sha256":PINS[11],"evidence_sha256":nimb.digest(evidence),"outcome":"OBSERVED"})
    r.dump(out/"nimb_journal.json",ledger.document());assert nimb.load(out/"nimb_journal.json",ledger.tip).document()==ledger.document()
    change=os.environ["GITHUB_SHA"];critic=ego.review(change,{"TRANSFER_INTELLIGENCE":{"verdict":"PASS" if qualified else "FAIL","receipt_sha256":nimb.digest(evidence),"change_sha":change}})
    report={"status":"RESEARCH_ONLY__SCIENTIFIC_HOLD","repo":repo,"run_id":os.getenv("GITHUB_RUN_ID"),"role":role,"beetle":{"batch":ack["batch_id"],"sequence":ack["last_sequence"],"items":triage["items_triaged"],"routes":len(triage["research_routes"]),"status":triage["status"],"source_verified":False,"training_labels_from_beetle":0},"results":results,"native_retention":retention,"qualified":qualified,"nimb_replay":True,"ego":critic,"snap":"NOT_EXECUTED","promoted":False,"GS_delta_awarded":0,"limitations":["actual historical peer artifacts and actual Beetle packet; feature exchange simulated within runner, no live peer requests","synthetic original R4 metadata and cost 0.04 chosen as experiment parameter; no observed real care utility","query selector is new trainable adapter, not original AKINATOR/TACHYON/AUTODIDACT/SAMURAI runtime","Beetle triage is unverified discovery only, no external search or new delivery by this exam","NIMB local journal, EGO shadow review not independent; SNAP not executed"]}
    r.dump(out/"result.json",report);print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
