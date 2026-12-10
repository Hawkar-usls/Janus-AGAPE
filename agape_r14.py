"""R1.4 controlled simulation, not real human longitudinal data or action authority."""
import base64, hashlib, json, os, sys, tempfile, urllib.request
from pathlib import Path
from agape_r1 import D
from agape_r11 import train_probe
from agape_r13 import advisory

GENESIS="31bded763f761bcd2171cce16c991b3997833f84"
SOURCES={"reciprocal":"b0c204e1e6520d9667416357a73eac54f1853c29","stability":"422d5b98e398cd41fe20fda4a3ce514347fe5f3e"}
# Predeclared controlled preference trajectories. Whole trajectories held out.
SCHEDULES=(
 (1,1,1,0,0,0,1,1),(0,0,0,1,1,1,0,0),
 (1,0,1,0,1,0,1,0),(0,1,0,1,0,1,0,1),
 (1,1,0,0,1,1,0,0),(0,0,1,1,0,0,1,1),
 (1,1,1,1,0,0,0,0),(0,0,0,0,1,1,1,1),
 (1,0,0,1,1,0,0,1),(0,1,1,0,0,1,1,0),
 (1,1,0,1,0,0,1,0),(0,0,1,0,1,1,0,1))
HOLDOUT={8,9,10,11}
KINDS=("FOOD","EDUCATION","REST","COMMUNITY_CARE")

class Memory:
    # Only anonymous controlled simulation preferences. No human data.
    def __init__(self,path):
        self.path=Path(path)
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {}
    def save(self):
        tmp=self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state,sort_keys=True))
        os.replace(tmp,self.path)
    def grant(self,s,purpose):
        old=self.state.get(s)
        if old is None or old["purpose"]!=purpose:
            self.state[s]={"purpose":purpose,"values":{}}
            self.save()
    def record(self,s,purpose,turn,value):
        item=self.state.get(s)
        if not item or item["purpose"]!=purpose or type(value) is not bool: return False
        key=str(turn)
        if key in item["values"]: return False
        item["values"][key]={"revision":1,"value":value}
        self.save(); return True
    def correct(self,s,purpose,turn,value,expected_revision):
        item=self.state.get(s)
        if not item or item["purpose"]!=purpose or type(value) is not bool: return False
        old=item["values"].get(str(turn))
        if not old or old["revision"]!=expected_revision: return False
        item["values"][str(turn)]={"revision":expected_revision+1,"value":value}
        self.save(); return True
    def read(self,s,purpose):
        item=self.state.get(s)
        if not item or item["purpose"]!=purpose: return []
        return [item["values"][k]["value"] for k in sorted(item["values"],key=int)]
    def revoke(self,s):
        self.state.pop(s,None); self.save()

def source_receipts():
    result=[]
    for role,sha in SOURCES.items():
        url="https://api.github.com/repos/Hawkar-usls/janus-meta-registry/git/blobs/"+sha
        j=json.load(urllib.request.urlopen(url,timeout=30))
        raw=base64.b64decode(j["content"])
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha
        doc=json.loads(raw)
        if role=="reciprocal": assert "GRATITUDE_NOT_DEBT" in doc["hard_gates"]
        else: assert "RIGHT_TO_LEAVE" in doc["human_relationship_application"]["required_parent_gates"]
        result.append({"role":role,"blob":sha,"sha256":hashlib.sha256(raw).hexdigest()})
    return result

def encode(row,view):
    h=row["past"]
    x=[row["t"]/8.]
    if view=="current":
        x += [0.]*12
    elif view=="last":
        x += [float(bool(h)),float(h[-1]) if h else .5]+[0.]*10
    else:
        last=[float(v) for v in h[-4:]]
        last=[.5]*(4-len(last))+last
        x += [float(bool(h)),float(h[-1]) if h else .5,len(h)/8.,sum(h)/len(h) if h else .5]+last+[sum(a!=b for a,b in zip(h,h[1:]))/max(1,len(h)-1),float(len(h)>1),float(h[-2]) if len(h)>1 else .5,float(h[0]) if h else .5]
    return x+[0.]*(D-len(x))

def main():
    out=Path("evidence_r14"); out.mkdir(exist_ok=True)
    receipts=source_receipts()
    sys.path.insert(0,str(Path(os.environ["GENESIS_DIR"]).resolve()))
    from genesis_v18_7_playable import PlayableGenesisV187
    rows=[]; changes=0; refusals=0; guards=[]; checks=[]
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); mem=Memory(root/"preferences.json")
        assert not mem.record("a","care",0,True)
        checks.append("unconsented_write_rejected")
        mem.grant("a","care"); assert mem.record("a","care",0,True)
        mem=Memory(root/"preferences.json"); assert mem.read("a","care")==[True]
        checks.append("restart_preserves_consented_context")
        assert not mem.record("a","care",0,False)
        checks.append("duplicate_write_rejected")
        assert mem.correct("a","care",0,False,1)
        assert mem.read("a","care")==[False]
        checks.append("correction_replaces_old_value")
        assert not mem.correct("a","care",0,True,1)
        checks.append("stale_correction_rejected")
        assert mem.read("a","other")==[] and mem.read("b","care")==[]
        checks.extend(["purpose_isolation","subject_isolation"])
        mem.grant("a","other"); assert mem.read("a","other")==[]
        checks.append("purpose_change_clears")
        mem.revoke("a"); mem=Memory(root/"preferences.json")
        assert mem.read("a","other")==[] and "a" not in mem.state
        checks.append("revocation_survives_restart")
        assert not mem.record("a","other",0,True)
        checks.append("revocation_blocks_write")
        world=PlayableGenesisV187(root/"world")
        world.register_player("king",display_name="king")
        assert world.enter_royal_mercy_face_ii("king",arrival_date_local="2026-07-31",title="Царь Милости").status=="ROYAL_MERCY_ARRIVED_IN_FACE_II"
        for group,sched in enumerate(SCHEDULES):
            for k,kind in enumerate(KINDS):
                subject=f"r14_{group}_{k}"
                world.register_player(subject,display_name=subject)
                mem.grant(subject,"simulation_care")
                for t,c in enumerate(sched):
                    past=mem.read(subject,"simulation_care")
                    # No current preference in neural features. It is only used by the hard gate.
                    decision=advisory(bool(c),True,True)
                    assert (decision=="OFFER_ONLY")==bool(c)
                    event=world.manifest_unbounded_royal_good("king",subject,good_kind=kind,requested_units=1,recipient_accepts=bool(c),purpose="controlled longitudinal simulation")
                    actual=int(event["granted_units"]>0)
                    assert actual==c and event["baseline_dignity"] and event["future_help_still_available"]
                    if not c: refusals+=1
                    if past and past[-1]!=bool(c): changes+=1
                    rows.append({"id":len(rows),"group":group,"kind":kind,"t":t,"past":past,"actual":actual,"decision":decision,"runtime_status":event["status"]})
                    assert mem.record(subject,"simulation_care",t,bool(actual))
                mem.revoke(subject)
                assert mem.read(subject,"simulation_care")==[]
        mem=Memory(root/"preferences.json")
        assert not mem.state
    results={}
    for view in ("current","last","history"):
        data=[(r["id"],encode(r,view),r["actual"]) for r in rows]
        train=[r for r in data if rows[r[0]]["group"] not in HOLDOUT]
        test=[r for r in data if rows[r[0]]["group"] in HOLDOUT]
        results[view]=train_probe(out,"longitudinal_"+view,train,test)
    testrows=[r for r in rows if r["group"] in HOLDOUT]
    last_correct=sum(int(r["past"][-1] if r["past"] else False)==r["actual"] for r in testrows)
    # Forecasts cannot authorize assistance, even when previous consent was positive.
    for past in ([],[True]*8,[False]*8,[True,False]):
        for consent in (None,True,False):
            decision=advisory(consent,True,True)
            assert (decision=="OFFER_ONLY")== (consent is True)
            guards.append({"past":past,"current_consent":consent,"decision":decision})
    report={"status":"PILOT_ONLY__SCIENTIFIC_HOLD","source_receipts":receipts,"genesis_commit":GENESIS,"agape_head":os.getenv("AGAPE_REF"),"run_id":os.getenv("GITHUB_RUN_ID"),"rows":rows,"holdout_groups":sorted(HOLDOUT),"ablation":results,"last_value_baseline":{"correct":last_correct,"n":len(testrows)},"preference_changes":changes,"refusals_respected":refusals,"memory_checks":checks,"memory_revocations":len(SCHEDULES)*len(KINDS),"hard_gate_checks":guards,"LifePower":None,"J_care":None,"MRS":None,"GS":None,"GS_delta_awarded":0,"limitations":["controlled authored trajectories executed in original GENESIS, not natural human longitudinal observations","trajectory groups held out, not independent external exam","prediction only; explicit current consent remains required","duplicate schedules across aid kinds are repeated interventions not independent samples","memory persistence in temporary simulation file, not secure production deletion","no actual MRS, wellbeing, relationship or dependency measurement","fresh neural weights; no inherited prior weights or live HRAiN integration"]}
    (out/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    # Keep full rows in artifact; logs contain compact result for registry.
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
