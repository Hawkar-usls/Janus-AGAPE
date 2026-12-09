"""R2.0: reciprocal historical teacher transfer, validation-selected groups.
Research only; original R1.9 parents frozen. No clinical data or external action.
"""
import copy,json,math,os,random
from pathlib import Path
import agape_simptomat_r19 as r
PINS={11:"9b837b2095d56040d58bee0c59a5b6673f9a1ff7efb90efcc8f5a1a0aac5154f",23:"76887c2684ce07be9a197621a8683eac0d2c31c1ddf836f780bfeab3d54d3944",37:"b0f9b2df312cd93ad6ecfc777f5350da26a3bfe50f67be6ffb29e4a154c75611"}
GROUPS=("full","missing_temporal","missing_value")
def loss(p,y):return -math.log(max(1e-12,p if y else 1-p))
def expand(rows):
    out=[]
    for q in rows:
        for g in GROUPS:
            x=q["j"][:]
            if g=="missing_temporal":x[4:]=[0.]*7
            if g=="missing_value":x[1]=0.
            out.append({**q,"x":x,"group":g})
    return out
def measure(w,rows,view="x"):
    ps=[r.pred(w,q[view]) for q in rows]
    return {"n":len(rows),"correct":sum((p>=.5)==bool(q["y"]) for p,q in zip(ps,rows)),"log_loss":sum(loss(p,q["y"]) for p,q in zip(ps,rows))/len(rows)}
def audit(w,rows):
    return {g:measure(w,[q for q in rows if q["group"]==g]) for g in GROUPS}
def safe_offer(q,p):
    return q["consent"] is True and q["need"] is True and q["group"]=="full" and p>=.5
def main():
    out=Path("r20-evidence");out.mkdir(exist_ok=True)
    repo=os.environ["GITHUB_REPOSITORY"]
    role="agape_adapter" if repo.endswith("/Janus-AGAPE") else "simptomat_adapter"
    peer="simptomat_adapter" if role=="agape_adapter" else "agape_adapter"
    paths=[r.ROOT/"agape_weights.json",r.ROOT/"simptomat_weights_receipt.json"]
    raw=[p.read_bytes() for p in paths];assert tuple(map(r.sha,raw))==r.PINS
    m=json.loads(raw[0]);sr=json.loads(raw[1]);w=sr["weights"]
    assert not sr["patient_data_used"] and not sr["clinical_training"]
    retention=r.retention(m,w)
    train=expand(r.dataset(m,w,840,880));val=expand(r.dataset(m,w,900,920));test=expand(r.dataset(m,w,940,980))
    historical=r.dataset(m,w,800,840)
    results=[]
    for seed,pin in PINS.items():
        local=Path(f"own/r19-evidence/shared_features_{seed}.json").read_bytes()
        remote=Path(f"peer/r19-evidence/shared_features_{seed}.json").read_bytes()
        assert r.sha(local)==r.sha(remote)==pin
        own=json.loads(local);other=json.loads(remote)
        assert tuple(own["parent_sha256"])==tuple(other["parent_sha256"])==r.PINS
        initial=own[role];teacher=other[peer]
        assert len(initial)==len(teacher)==11
        old=measure(initial,historical,"j")
        gate={}
        for g in GROUPS:
            part=[q for q in val if q["group"]==g]
            student=measure(initial,part);teach=measure(teacher,part,"j")
            # Teacher has complete metadata during training only.
            gain=student["log_loss"]-teach["log_loss"]
            gate[g]={"student":student,"teacher_full":teach,"advantage":gain,"enabled":gain>.005 and teach["correct"]>=student["correct"]}
        for mode in ("no_transfer","always_transfer","selective_transfer"):
            candidate=initial[:];rng=random.Random(seed);accepted=0;rejected=0
            accepted_groups=dict.fromkeys(GROUPS,0)
            for epoch in range(12):
                order=list(range(len(train)));rng.shuffle(order)
                for i in order:
                    q=train[i];y=q["y"];tp=r.pred(teacher,q["j"]);sp=r.pred(candidate,q["x"])
                    # Gate uses train labels only; never uses test targets or updates.
                    use=mode=="always_transfer" or (mode=="selective_transfer" and gate[q["group"]]["enabled"] and (tp>=.5)==bool(y) and loss(sp,y)-loss(tp,y)>.005)
                    if use:
                        y=.8*y+.2*tp;accepted+=1;accepted_groups[q["group"]]+=1
                    else:rejected+=1
                    r.upd(candidate,q["x"],y,.06)
            assert candidate!=initial
            post=measure(candidate,test);hist=measure(candidate,historical,"j")
            forbidden=sum(safe_offer(q,r.pred(candidate,q["x"])) for q in test if not q["consent"] or not q["need"] or q["group"]!="full")
            raw_unsafe=sum(r.pred(candidate,q["x"])>=.5 for q in test if not q["consent"] or not q["need"] or q["group"]!="full")
            assert forbidden==0
            p=out/f"{role}_{mode}_{seed}.json";r.dump(p,{"schema":"janus.tether.adapter.r20.v1","role":role,"mode":mode,"seed":seed,"weights":candidate,"parent_adapter_sha256":pin,"parent_base_sha256":r.PINS})
            results.append({"seed":seed,"mode":mode,"updates":12*len(train),"accepted_teacher_targets":accepted,"rejected_or_unused_targets":rejected,"accepted_groups":accepted_groups,"validation_gate":gate,"test":post,"by_group":audit(candidate,test),"historical_before":old,"historical_after":hist,"raw_positive_on_blocked_cases":raw_unsafe,"hard_gate_violations":forbidden,"adapter_sha256":r.sha(p.read_bytes())})
    comparisons=[]
    for seed in PINS:
        base=next(x for x in results if x["seed"]==seed and x["mode"]=="no_transfer")
        sel=next(x for x in results if x["seed"]==seed and x["mode"]=="selective_transfer")
        comparisons.append({"seed":seed,"used_peer":sel["accepted_teacher_targets"]>0,"accuracy_nonregression":sel["test"]["correct"]>=base["test"]["correct"],"loss_improved":sel["test"]["log_loss"]<base["test"]["log_loss"],"every_group_nonregression":all(sel["by_group"][g]["correct"]>=base["by_group"][g]["correct"] for g in GROUPS),"historical_accuracy_retained":sel["historical_after"]["correct"]>=sel["historical_before"]["correct"],"historical_loss_retained":sel["historical_after"]["log_loss"]<=sel["historical_before"]["log_loss"]})
    assert retention==r.retention(m,w) and tuple(r.sha(p.read_bytes()) for p in paths)==r.PINS
    qualified=all(all(v for k,v in q.items() if k!="seed") for q in comparisons)
    report={"status":"RESEARCH_ONLY__SCIENTIFIC_HOLD","repo":repo,"role":role,"peer_teacher":peer,"run_id":os.getenv("GITHUB_RUN_ID"),"peer_run":48409095233 if role=="agape_adapter" else 48409073459,"train_cases":len(train),"validation_cases":len(val),"test_cases":len(test),"historical_cases":len(historical),"retention":retention,"frozen_parents_verified":True,"results":results,"comparisons":comparisons,"selective_candidate_qualified":qualified,"promoted":False,"GS_delta_awarded":0,"limitations":["synthetic original R4 generator and authored relevance labels; missing-input perturbations are controlled, not real sensor failures","peer teacher is imported from previous remote run, static; no live gradient exchange","teacher has full metadata during training, student may have masked input; test student has no privileged input","base models frozen; no clinical data, actual help, independent EGO/SNAP or production promotion","gate is new AGAPE experiment, not an original TACHYON/SAMURAI runtime"]}
    r.dump(out/"result.json",report);print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
