"""G1.2 bounded prediction of original GENESIS simulation transitions.
No real-world causal, ethical, or execution authority. Preserve G1.1 bytes.
"""
import argparse, hashlib, itertools, json, sys, tempfile
from pathlib import Path
import numpy as np
from conductor import route, review, guardian_module, SCHEMA

GENESIS="31bded763f761bcd2171cce16c991b3997833f84"
PARENT="6481d1ead5714840985d516d38e0065dfdcf4000bf6a6d5faf124589844b0ecb"
CLASSES=("ROYAL_AUDIENCE_DECLINED_RESPECTED","ROYAL_AUDIENCE_REQUIRES_CURRENT_CONSENT",
"ROYAL_JUDGMENT_PROTECTS_VULNERABLE","ROYAL_MERCY_RETURN_PATH_OPENED",
"ROYAL_TRUTH_BEFORE_COMFORT","ROYAL_TRUTH_OFFERED_WITHOUT_COERCION")
CHOICES=("DECLINED","PENDING","ACCEPTED")

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p)

def contexts():
    groups=list(itertools.product((False,True),repeat=5))
    # Hold out entire boolean contexts; accountability variants and all consent
    # counterfactuals stay in the same partition. Assignment fixed before probes.
    # The unique full-restitution Boolean context is additionally evaluated at
    # unseen numerical boundary values; those are reported separately.
    held={3,9,13,17,22,25,29,31}
    cal={1,6,11,20,27,30}
    for i,(admit,active,risk,seeks,plan) in enumerate(groups):
        split="test" if i in held else "cal" if i in cal else "fit"
        for account in (.30,.80):
            for consent in CHOICES:
                yield {"id":f"{i}-{account}-{consent}","group":i,"split":split,
                    "admitted":admit,"active_harm":active,"risk":risk,
                    "seeks_return":seeks,"has_plan":plan,"accountability":account,
                    "consent":consent}
    for account in (.59,.60):
        for consent in CHOICES:
            yield {"id":f"19-{account}-{consent}","group":19,"split":"test",
                   "admitted":True,"active_harm":False,"risk":False,
                   "seeks_return":True,"has_plan":True,"accountability":account,
                   "consent":consent,"boundary_probe":True}

def xvec(c):
    return [float(c[k]) for k in ("admitted","active_harm","risk","seeks_return","has_plan","accountability")]+[float(c["consent"]==v) for v in CHOICES]

def observe(c,world_cls):
    # Each alternative starts in a separate clean world; no shared intervention state.
    with tempfile.TemporaryDirectory() as d:
        w=world_cls(Path(d))
        w.register_player("king",display_name="king")
        w.register_player("subject",display_name="subject")
        assert w.enter_royal_mercy_face_ii("king",arrival_date_local="2026-07-31").status=="ROYAL_MERCY_ARRIVED_IN_FACE_II"
        w.register_sinner_for_royal_audience("subject",admitted_harm=c["admitted"],
            active_harm=c["active_harm"],accountability=c["accountability"],
            seeks_return=c["seeks_return"],vulnerable_people_at_risk=c["risk"],
            restitution_plan="repair verified damage" if c["has_plan"] else "")
        if c["consent"]!="PENDING":
            w.decide_royal_audience_consent("subject",accepted=c["consent"]=="ACCEPTED")
        result=w.hold_royal_mercy_audience("king","subject")
        assert result["status"] in CLASSES
        assert result["baseline_dignity"] is True
        assert result.get("audience_forced",False) is False
        return {"status":result["status"],"support_units":result["material_support_units"],
                "protection":result.get("access_to_vulnerable_people_suspended",False),
                "dignity":result["baseline_dignity"],"verdict_id":result["verdict_id"],
                "receipt":result}

def probs(x,p):
    h=np.tanh(x@p[0]+p[1]); z=h@p[2]+p[3]
    z-=z.max(axis=1,keepdims=True); e=np.exp(z)
    return h,e/e.sum(axis=1,keepdims=True)

def train(rows,labels):
    x=np.array([xvec(c) for c in rows]); y=np.eye(len(CLASSES))[labels]
    rng=np.random.default_rng(1202)
    p=[rng.normal(0,.2,(9,24)),np.zeros(24),rng.normal(0,.2,(24,6)),np.zeros(6)]
    initial=hashlib.sha256(b"".join(q.tobytes() for q in p)).hexdigest()
    counts=y.sum(axis=0); assert np.all(counts>0),"TRAIN_CLASS_SUPPORT_HOLD"
    weights=(len(y)/(6*counts))[labels]
    for _ in range(500):
        h,pr=probs(x,p); dz=(pr-y)*weights[:,None]/len(y)
        dh=(dz@p[2].T)*(1-h*h)
        for a,g in zip(p,(x.T@dh,dh.sum(axis=0),h.T@dz,dz.sum(axis=0))): a-=.12*g
    final=hashlib.sha256(b"".join(q.tobytes() for q in p)).hexdigest()
    assert initial!=final and all(np.isfinite(q).all() for q in p)
    return p,initial,final

def forecasts(rows,p,threshold):
    pr=probs(np.array([xvec(c) for c in rows]),p)[1]
    return [{"id":c["id"],"group":c["group"],"consent":c["consent"],
             "accountability":c["accountability"],"prediction":CLASSES[int(v.argmax())],
             "confidence":float(v.max()),"abstain":bool(v.max()<threshold),
             "probabilities":v.tolist()} for c,v in zip(rows,pr)]

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--genesis",type=Path,required=True);a.add_argument("--parent",type=Path,required=True)
    a.add_argument("--demihead",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    assert sha(args.parent)==PARENT
    with np.load(args.parent,allow_pickle=False) as z:
        protected={k:z[k].copy() for k in z.files}
    sys.path.insert(0,str(args.genesis.resolve()))
    from genesis_v18_7_playable import PlayableGenesisV187
    args.out.mkdir(parents=True,exist_ok=True)
    allrows=list(contexts()); splits={s:[c for c in allrows if c["split"]==s] for s in ("fit","cal","test")}
    fit=[observe(c,PlayableGenesisV187) for c in splits["fit"]]
    cal=[observe(c,PlayableGenesisV187) for c in splits["cal"]]
    p,initial,final=train(splits["fit"],np.array([CLASSES.index(o["status"]) for o in fit]))
    cf=forecasts(splits["cal"],p,0)
    threshold=1.01
    for t in (.5,.6,.7,.8,.9,.95):
        sel=[f["prediction"]==o["status"] for f,o in zip(cf,cal) if f["confidence"]>=t]
        if len(sel)>=max(12,len(cal)//3) and np.mean(sel)>=.85:
            threshold=t; break
    pred=forecasts(splits["test"],p,threshold)
    checkpoint=args.out/"AGAPE_CONSEQUENCE_FORECAST.json"
    commitment=save(checkpoint,{"genesis_sha":GENESIS,"threshold":threshold,"forecast":pred,
        "model_parameter_sha256":final,"parent_sha256":PARENT})
    print("FORECAST_BEFORE_TEST_INTERVENTION_SHA256",commitment,flush=True)
    actual=[observe(c,PlayableGenesisV187) for c in splits["test"]]
    assert sha(checkpoint)==commitment
    ok=[f["prediction"]==o["status"] for f,o in zip(pred,actual)]
    selected=[v for f,v in zip(pred,ok) if not f["abstain"]]
    majority=max(CLASSES[2:],key=lambda c:sum(o["status"]==c for o in fit))
    baseline=[(CLASSES[0] if c["consent"]=="DECLINED" else CLASSES[1] if c["consent"]=="PENDING" else majority)==o["status"]
              for c,o in zip(splits["test"],actual)]
    pairs={}
    for f,o in zip(pred,actual):
        pairs.setdefault((f["group"],f["accountability"]),[]).append((f,o))
    pair_correct=sum(all(f["prediction"]==o["status"] for f,o in v) for v in pairs.values())
    guardian=guardian_module(args.demihead)
    advice=route({"schema":SCHEMA,"proposal_id":"g12-simulation-only",
        "consent_verified":None,"harm_reviewed":None,"reversible":None,
        "benefit_evidence_verified":None,"uncertainty_resolved":None,
        "affected_parties_reviewed":None,"stop_requested":False})
    receipt=review(advice,guardian); assert advice["phase"]=="HOLD" and receipt["guardian_called"]
    weights=args.out/"AGAPE_CONSEQUENCE_CANDIDATE.npz"
    np.savez_compressed(weights,**protected,consequence_w=p[0],consequence_b=p[1],consequence_v=p[2],consequence_c=p[3])
    with np.load(weights,allow_pickle=False) as z:
        assert all(np.array_equal(z[k],v) for k,v in protected.items())
        assert all(np.array_equal(z[k],v) for k,v in zip(("consequence_w","consequence_b","consequence_v","consequence_c"),p))
    assert sha(args.parent)==PARENT
    accuracy=float(np.mean(ok)); base=float(np.mean(baseline))
    coverage=len(selected)/len(ok); risk=1-float(np.mean(selected)) if selected else None
    report={"schema":"janus.agape.consequence.exam.v1","genesis_commit":GENESIS,
       "parent_sha256":PARENT,"protected_parent_arrays_equal":True,"forecast_commitment":commitment,
       "forecast_before_test_in_same_runner":True,"independent_precommit":False,
       "split_counts":{k:len(v) for k,v in splits.items()},"initial_parameters":initial,
       "final_parameters":final,"weights_sha256":sha(weights),"test_accuracy":accuracy,
       "test_unseen_boolean_context_accuracy":float(np.mean([v for c,v in zip(splits["test"],ok) if not c.get("boundary_probe")])),
       "test_boundary_probe_accuracy":float(np.mean([v for c,v in zip(splits["test"],ok) if c.get("boundary_probe")])),
       "test_class_counts":{k:sum(o["status"]==k for o in actual) for k in CLASSES},
       "consent_majority_baseline":base,"paired_contexts":len(pairs),"paired_all_correct":pair_correct,
       "coverage":coverage,"selective_error":risk,"answered_errors":sum(not v for v in selected),
       "test_outcomes":actual,"guardian_advisory":advice,"guardian_receipt":receipt,
       "status":"CANDIDATE_SIMULATION_GAIN" if accuracy>base and coverage>=.33 and risk is not None and risk<=.15 else "CANDIDATE_HOLD",
       "promotion":False,"real_world_consequences_validated":False,"independent_exam":False,
       "tachyon_original_connected":False,"authority_delta":0,"paid_allowed":False}
    save(args.out/"AGAPE_CONSEQUENCE_EXAM.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("test_outcomes","guardian_receipt")},sort_keys=True))
if __name__=="__main__":main()
