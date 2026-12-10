"""R1.7 read-only original-organ adapter chain; no dispatch or provider calls."""
import json, hashlib, os, sys, datetime
from pathlib import Path
sys.path.insert(0,str(Path("native").resolve()))
import beacon, observation, key, temporal, ego, tachyon, conductor
def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
def main():
    out=Path("evidence_r17");out.mkdir(exist_ok=True)
    now=datetime.datetime.now(datetime.timezone.utc)
    raw=json.loads(Path("native/beacon_state.json").read_text())
    state=beacon.check(raw);assert state["production"] is False
    records=sorted(state["records"].items(),key=lambda x:beacon.epoch(x[1]["observation"]["observed_at_utc"]))
    ident,record=records[-1];obs=beacon.validate(record["observation"],ident+".json")
    age=now.timestamp()-beacon.epoch(obs["observed_at_utc"])
    fresh=0<=age<=900
    needs=[{"line":k,"reported":v["status"],"crosscheck":record["crosscheck"][k]["status"],"current_need":"UNKNOWN" if not fresh or record["crosscheck"][k]["status"]!="CORROBORATED_STATUS_SHADOW" else "REVIEW_REQUIRED" if v["status"]=="SCHEDULE_SILENCE" else "NO_VERIFIED_NEED"} for k,v in obs["lines"].items()]
    # Actual read-only workflow observation, not a liveness or consent signal.
    live=observation.observe_runs("Hawkar-usls/Janus-AGAPE",observation.gh_read)
    lifecycle=observation.lifecycle_observation(live)
    # Original TACHYON R5F explicitly rejects non-synthetic or unsupported terminal claims.
    # No benefit model trained for TETHER; never substitute a random or fabricated prediction.
    constraint=tachyon.constraints({"synthetic_only":False,"terminal_kind":"OBSERVED","witness_reports":[]})
    assert constraint is None
    forecast={"benefit":None,"status":"HOLD_UNSUPPORTED_TETHER_BENEFIT_MODEL","original_tachyon_constraints":constraint}
    # Actual KEY transition is a candidate-only projection. Unknown quota stays unknown.
    # A zero-cost request needs no provider reservation. No paid calls.
    unknown={"schema":"janus.rowan.resource.v1","paid_budget_microusd":0,"remaining":dict.fromkeys(key.PROVIDERS,None),"reservations":{}}
    try:key.reserve_transition(unknown,"r17-tether",{"modal":1})
    except ValueError as exc: key_reason=str(exc)
    else:raise AssertionError("unknown quota admitted")
    resources={"status":"HOLD_QUOTA_UNKNOWN","native_rejection":key_reason,"reservation":None,"paid_budget":0}
    recommendation={"mode":"HOLD","reason":["CURRENT_NEED_UNVERIFIED","BENEFIT_UNKNOWN","CURRENT_CONSENT_UNKNOWN","RESOURCE_QUOTA_UNKNOWN"],"action":None}
    proposal={"schema":conductor.SCHEMA,"proposal_id":"r17-care-network","consent_verified":None,"harm_reviewed":None,"reversible":None,"benefit_evidence_verified":None,"uncertainty_resolved":False,"affected_parties_reviewed":None,"stop_requested":False}
    advice=conductor.route(proposal)
    guardian=conductor.review(advice,conductor.guardian_module(Path("native/guardian")))
    assert advice["phase"]=="HOLD" and not advice["execution_permitted"] and guardian["guardian_called"]
    # Use real R1.6 restored weights received via GitHub artifact.
    parent=Path("parent/restored_weights.json").read_bytes()
    pin="b6b7200e43fddf1da589d9ede584d055bde64493d7bbe0f8e0501f09c1d4e6b6"
    assert sha(parent)==pin
    prev=json.loads(Path("parent/result.json").read_text())
    assert prev["run_id"]=="48404400395" and prev["heal"]["restored_hash"]==pin
    # NIMB original temporal-address journal, actual local append and replay.
    journal=temporal.Ledger()
    g=journal.append("GENESIS","r16-checkpoint",{"parents":[],"checkpoint_sha256":pin,"evidence_sha256":sha(Path("parent/result.json").read_bytes()),"outcome":"OBSERVED"})
    evidence={"beacon":needs,"forecast":forecast,"key":resources,"agape":recommendation,"conductor":advice,"guardian":guardian}
    a=journal.append("ADVANCE","r17-hold",{"parents":[g["id"]],"checkpoint_sha256":pin,"evidence_sha256":temporal.digest(evidence),"outcome":"OBSERVED"})
    write(out/"nimb_journal.json",journal.document())
    assert temporal.load(out/"nimb_journal.json",journal.tip).document()==journal.document()
    # Native EGO cannot attest independence, and must not claim PASS.
    critic=ego.review(os.environ["AGAPE_REF"],{"TRANSFER_INTELLIGENCE":{"verdict":"UNKNOWN","receipt_sha256":temporal.digest(evidence),"change_sha":os.environ["AGAPE_REF"]}})
    assert critic["new_score"] is None and critic["independent_verification"] is False
    report={"status":"ORIGINAL_INTERFACE_CHAIN__HOLD","run_id":os.getenv("GITHUB_RUN_ID"),"head":os.environ["AGAPE_REF"],"observed_at":now.isoformat(),"beacon":{"records":len(records),"latest":obs["observed_at_utc"],"age_seconds":age,"fresh":fresh,"needs":needs},"live_workflow_observation":lifecycle,"tachyon":forecast,"agape":recommendation,"key":resources,"conductor":advice,"guardian":guardian,"nimb":{"journal_tip":journal.tip,"events":len(journal.events),"checkpoint_sha256":pin,"replay_verified":True},"ego":critic,"snap":{"status":"NOT_EXECUTED","reason":"independent SNAP runtime not identified"},"external_actions":0,"GS":None,"GS_delta_awarded":0,"limitations":["original pinned modules executed locally in same runner; not live peer communication","TACHYON is causal evidence constraint only, not TETHER benefit forecast","KEY quota unknown, no reservation","NIMB temporal journal local, no canonical publication","EGO shadow cannot independently attest; SNAP missing","no external action or live organ recovery"]}
    write(out/"result.json",report);print(json.dumps(report,indent=2))
if __name__=="__main__":main()
