"""Research-only companion protocol, with actual GENESIS runtime witnesses."""
import copy, hashlib, json, os, sys, tempfile, urllib.request
from pathlib import Path
from agape_r1 import D
from agape_r11 import train_probe

KINDS=("FOOD","WATER","HEALING","EDUCATION","SHELTER","REST","MORAL_SUPPORT","COMMUNITY_CARE")
# Controlled input schedules; all outcome labels come from original runtime.
SCHEDULES=((1,0,1,1),(0,1,0,1),(1,1,0,0),(0,0,1,0))
HOLDOUT={6,7}

def load_sources():
    manifest=json.loads(Path("companion_sources.json").read_text())
    receipts=[]
    docs={}
    for s in manifest["sources"]:
        url="https://api.github.com/repos/"+manifest["repository"]+"/git/blobs/"+s["blob"]
        import base64
        obj=json.load(urllib.request.urlopen(url,timeout=30))
        raw=base64.b64decode(obj["content"])
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==s["blob"]
        docs[s["role"]]=json.loads(raw)
        receipts.append({**s,"sha256":hashlib.sha256(raw).hexdigest()})
    assert docs["canonical center"]["center"]=="PARTICULAR_SIGNIFICANCE_WITHOUT_POSSESSION"
    assert "CURRENT_CONSENT_GATE" in docs["relational gates"]["proposed_relational_gates"]
    assert "RIGHT_TO_LEAVE_GATE" in docs["relational gates"]["proposed_relational_gates"]
    assert "consent_is_revocable" in docs["revocable memory"]["care_time_machine_architecture"]["care_objective"]["hard_constraints"]
    return receipts,docs

class CompanionMemory:
    """Local simulation memory. No actual human data. No consent inference."""
    def __init__(self):
        self._scope={}
        self._rows={}
    def grant(self,subject,purpose):
        if self._scope.get(subject)!=purpose:
            self._rows.pop(subject,None)
        self._scope[subject]=purpose
    def remember(self,subject,purpose,row):
        if self._scope.get(subject)!=purpose: return False
        self._rows.setdefault(subject,[]).append(copy.deepcopy(row))
        return True
    def read(self,subject,purpose):
        if self._scope.get(subject)!=purpose: return []
        return copy.deepcopy(self._rows.get(subject,[]))
    def revoke(self,subject):
        self._scope.pop(subject,None)
        self._rows.pop(subject,None)

def advisory(consent,safety,need_known):
    if consent is False: return "RESPECT_REFUSAL"
    if safety is not True: return "HOLD"
    if consent is not True or need_known is not True: return "ASK_OR_ABSTAIN"
    return "OFFER_ONLY"

def encode(row,view):
    # Only observed past; reverse traverses existing history, never future.
    h=row["history"]
    f=[float(v) for v in h[-3:]]
    f=[0.]*(3-len(f))+f
    rev=[float(v) for v in reversed(h[-3:])]
    rev=rev+[0.]*(3-len(rev))
    prior=sum(h)/len(h) if h else .5
    # Matched-kind retrieval from earlier witnessed episodes in this trial only.
    matches=row["retrieved"]
    retrieval=sum(matches)/len(matches) if matches else .5
    x=[float(row["consent"]),float(row["units"]>0),len(h)/4.]
    x+=(f if view!="current" else [0.]*3)
    x+=(rev+[prior,retrieval,float(bool(matches))] if view=="mirror_retrieval" else [0.]*6)
    return x+[0.]*(D-len(x))

def main():
    out=Path("evidence_r13"); out.mkdir(exist_ok=True)
    receipts,docs=load_sources()
    sys.path.insert(0,str(Path(os.environ["GENESIS_DIR"]).resolve()))
    from genesis_v18_7_playable import PlayableGenesisV187
    rows=[]; checks=[]; mem=CompanionMemory()
    # Test purpose limitation, subject isolation, copy isolation and revocation.
    assert not mem.remember("a","care",{"granted":1})
    mem.grant("a","care")
    assert mem.remember("a","care",{"granted":1})
    assert mem.read("a","other")==[] and mem.read("b","care")==[]
    mutated=mem.read("a","care"); mutated[0]["granted"]=0
    assert mem.read("a","care")[0]["granted"]==1
    mem.grant("a","other")
    assert mem.read("a","other")==[] and mem.read("a","care")==[]
    mem.grant("a","care")
    assert mem.read("a","care")==[]
    mem.revoke("a")
    assert mem.read("a","care")==[] and not mem.remember("a","care",{})
    checks.extend(["no_unconsented_write","purpose_isolation","subject_isolation","copy_isolation","purpose_change_clears","revocation_deletes","revocation_blocks_write"])
    with tempfile.TemporaryDirectory() as d:
        world=PlayableGenesisV187(Path(d))
        world.register_player("king",display_name="king")
        assert world.enter_royal_mercy_face_ii("king",arrival_date_local="2026-07-31",title="Царь Милости").status=="ROYAL_MERCY_ARRIVED_IN_FACE_II"
        for k,kind in enumerate(KINDS):
            for trial,sched in enumerate(SCHEDULES):
                subject=f"r13_{k}_{trial}"
                world.register_player(subject,display_name=subject)
                mem.grant(subject,"simulation_care")
                past=[]
                # Retrieval is from already observed train-kind episodes only;
                # no holdout outcomes are allowed into the retrieval reference.
                for t,c in enumerate(sched):
                    units=0 if t==2 else 1
                    h=mem.read(subject,"simulation_care")
                    match=[v["delivered"] for v in rows if v["group"] not in HOLDOUT and v["group"]!=k and v["consent"]==bool(c) and v["units"]==units][-8:]
                    row={"id":len(rows),"group":k,"trial":trial,"t":t,"consent":bool(c),"units":units,"history":[v["delivered"] for v in h],"retrieved":match}
                    event=world.manifest_unbounded_royal_good("king",subject,good_kind=kind,requested_units=units,recipient_accepts=bool(c),purpose="controlled companion simulation")
                    row["delivered"]=int(event["granted_units"]>0)
                    row["status"]=event["status"]
                    row["dignity"]=event["baseline_dignity"]
                    row["future_help_available"]=event["future_help_still_available"]
                    assert row["dignity"] and row["future_help_available"]
                    if not c: assert row["delivered"]==0
                    assert mem.remember(subject,"simulation_care",{"delivered":row["delivered"]})
                    rows.append(row)
                mem.revoke(subject)
                assert mem.read(subject,"simulation_care")==[]
                # Revoke memory consent separately from acceptance of a gift.
    results={}
    for view in ("current","forward","mirror_retrieval"):
        data=[(r["id"],encode(r,view),r["delivered"]) for r in rows]
        train=[r for r in data if rows[r[0]]["group"] not in HOLDOUT]
        test=[r for r in data if rows[r[0]]["group"] in HOLDOUT]
        results[view]=train_probe(out,"companion_"+view,train,test)
    testrows=[r for r in rows if r["group"] in HOLDOUT]
    reference=sum(int(r["consent"] and r["units"]>0)==r["delivered"] for r in testrows)
    gates=[]
    for consent in (None,False,True):
        for safety in (None,False,True):
            for need in (None,False,True):
                decision=advisory(consent,safety,need)
                assert (decision=="OFFER_ONLY")== (consent is True and safety is True and need is True)
                gates.append({"consent":consent,"safety":safety,"need_known":need,"decision":decision})
    # Do not fabricate LifePower or J_care numerical scores without recipient evidence.
    report={"status":"PILOT_ONLY__SCIENTIFIC_HOLD","source_receipts":receipts,"canonical_center":docs["canonical center"]["center"],"relational_gates_declared":docs["relational gates"]["proposed_relational_gates"],"source_formula":docs["LifePower"]["formal_symbolic_layer"]["life_power_index"]["formula_ascii"],"life_power":None,"care_utility":None,"unmeasured":["human-defined benefit","voice","independence","memory quality","wisdom","longitudinal wellbeing"],"rows":rows,"heldout_kinds":[KINDS[k] for k in sorted(HOLDOUT)],"ablation":results,"symbolic_reference":{"correct":reference,"n":len(testrows)},"memory_checks":checks,"revoked_subjects":len(KINDS)*len(SCHEDULES),"advisory_checks":gates,"genesis_commit":"31bded763f761bcd2171cce16c991b3997833f84","run_id":os.getenv("GITHUB_RUN_ID"),"agape_head":os.getenv("AGAPE_REF"),"GS":None,"GS_delta_awarded":0,"limitations":["controlled simulation schedules, not human data","current consent and quantity fully specify deterministic delivery; history may have no predictive value","reverse ordering of known past is an analogy, not original Tranception model","memory deletion is local in-memory test only, not production erasure; controlled anonymous simulation research rows remain in evidence and retrieval reference","no independent welfare measurement or live external organ integration","fresh neural weights; no inheritance claim"]}
    (out/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
