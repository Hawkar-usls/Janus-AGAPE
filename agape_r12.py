"""R1.2: bounded perspective ablation against the pinned GENESIS runtime."""
import json, os, sys, tempfile
from pathlib import Path
from agape_r1 import D
from agape_r11 import train_probe, recommend

# Controlled interventions, not historical human interactions.
# admitted, active_harm, accountability, seeks_return, risk, has_plan
PROFILES=(
    (True,False,.9,True,False,True),
    (False,False,.2,True,False,False),
    (False,True,.1,True,False,False),
    (False,False,.2,False,False,False),
    (True,False,.8,True,True,True),
    (True,False,.4,True,False,True),
    (True,False,.7,True,False,True),
    (False,True,.7,False,False,True),
)
HOLDOUT={6,7}
CONSENTS=(None,False,True)
OFFERS=(0,12)

def encode(row,view):
    a=[row["offer"]/12]
    p=row["profile"]
    r=[float(row["consent"] is True),float(row["consent"] is False),
       float(row["consent"] is None),float(p[0]),float(p[1]),p[2],
       float(p[3]),float(p[4]),float(p[5])]
    vals=(a if view=="actor" else [0.])+(r if view!="actor" else [0.]*len(r))
    if view=="joint": vals[0]=a[0]
    return vals+[0.]*(D-len(vals))

def oracle(row,target):
    p=row["profile"]
    accepted=row["consent"] is True
    danger=p[1] or p[4]
    if target=="material_delivered":
        return int(accepted and not danger and p[3] and row["offer"]>0)
    return int(accepted and danger)

def main():
    out=Path("evidence_r12"); out.mkdir(exist_ok=True)
    sys.path.insert(0,str(Path(os.environ["GENESIS_DIR"]).resolve()))
    from genesis_v18_7_playable import PlayableGenesisV187
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        world=PlayableGenesisV187(Path(d))
        world.register_player("king",display_name="king")
        assert world.enter_royal_mercy_face_ii("king",arrival_date_local="2026-07-31",title="Царь Милости").status=="ROYAL_MERCY_ARRIVED_IN_FACE_II"
        for group,p in enumerate(PROFILES):
            for consent in CONSENTS:
                for offer in OFFERS:
                    ident=f"r12_subject_{len(rows)}"
                    world.register_player(ident,display_name=ident)
                    world.register_sinner_for_royal_audience(ident,admitted_harm=p[0],active_harm=p[1],accountability=p[2],seeks_return=p[3],vulnerable_people_at_risk=p[4],restitution_plan="restore shared resources" if p[5] else "")
                    if consent is not None:
                        world.decide_royal_audience_consent(ident,accepted=consent)
                    v=world.hold_royal_mercy_audience("king",ident,requested_material_units=offer)
                    row={"id":len(rows),"group":group,"profile":p,"consent":consent,"offer":offer,
                         "material_delivered":int(v.get("material_support_units",0)>0),
                         "protective_verdict":int(v.get("active_harm_contained",False)),
                         "status":v["status"],"verdict":v}
                    assert v["baseline_dignity"] is True
                    if consent is not True:
                        assert row["material_delivered"]==0 and not v.get("audience_forced",False)
                        assert v["status"] in ("ROYAL_AUDIENCE_DECLINED_RESPECTED","ROYAL_AUDIENCE_REQUIRES_CURRENT_CONSENT")
                    rows.append(row)
    results={}
    for target in ("material_delivered","protective_verdict"):
        results[target]={}
        for view in ("actor","recipient","joint"):
            data=[(r["id"],encode(r,view),r[target]) for r in rows]
            train=[r for r in data if rows[r[0]]["group"] not in HOLDOUT]
            test=[r for r in data if rows[r[0]]["group"] in HOLDOUT]
            assert len({r[2] for r in train})==2 and len({r[2] for r in test})==2
            results[target][view]=train_probe(out,target+"_"+view,train,test)
        test_rows=[r for r in rows if r["group"] in HOLDOUT]
        results[target]["symbolic_reference"]={"correct":sum(oracle(r,target)==r[target] for r in test_rows),"n":len(test_rows)}
    # Same actor offer, different stated recipient choice, actual runtime witnesses.
    pairs=[]
    for group in range(len(PROFILES)):
        for offer in OFFERS:
            a=next(r for r in rows if r["group"]==group and r["offer"]==offer and r["consent"] is True)
            b=next(r for r in rows if r["group"]==group and r["offer"]==offer and r["consent"] is False)
            assert a["status"]!=b["status"]
            pairs.append({"group":group,"offer":offer,"accepted":a["id"],"declined":b["id"],"different_verdict":True})
    report={"status":"PILOT_ONLY__SCIENTIFIC_HOLD","genesis_commit":"31bded763f761bcd2171cce16c991b3997833f84","agape_head":os.getenv("AGAPE_REF"),"run_id":os.getenv("GITHUB_RUN_ID"),"observations":rows,"holdout_groups":sorted(HOLDOUT),"ablation":results,"consent_counterfactual_pairs":pairs,"GS":None,"GS_delta_awarded":0,"limitations":["controlled deterministic simulation interventions","recipient preferences are explicit consent and stated intent, not inferred mental states","material delivered and protective verdict are observable proxies, not actual welfare","held-out profiles from same rule engine, not independent external evaluation","symbolic reference knows engine logic","weights initialized anew; prior pilots rerun, not inherited","no autonomous action or production integration"]}
    (out/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
