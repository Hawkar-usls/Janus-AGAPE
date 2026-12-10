"""R1.5 actual GENESIS reciprocal witnesses + sandbox TETHER + original Guardian advisory."""
import os,sys,json,tempfile,base64,hashlib,urllib.request
from pathlib import Path
from agape_tether import Account,Tether,digest
from conductor import route,review,guardian_module,SCHEMA

def main():
    out=Path("evidence_r15");out.mkdir(exist_ok=True)
    sha="b0c204e1e6520d9667416357a73eac54f1853c29"
    item=json.load(urllib.request.urlopen("https://api.github.com/repos/Hawkar-usls/janus-meta-registry/git/blobs/"+sha,timeout=30))
    raw=base64.b64decode(item["content"])
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha
    doc=json.loads(raw)
    for gate in ("GRATITUDE_NOT_DEBT","PROTECT_THE_HELPER","CARE_NOT_CAPTURE"): assert gate in doc["hard_gates"]
    sys.path.insert(0,str(Path(os.environ["GENESIS_DIR"]).resolve()))
    from genesis_v18_7_playable import PlayableGenesisV187
    observations=[]
    with tempfile.TemporaryDirectory() as d:
        w=PlayableGenesisV187(Path(d))
        w.register_player("king",display_name="king")
        assert w.enter_royal_mercy_face_ii("king",arrival_date_local="2026-07-31").status=="ROYAL_MERCY_ARRIVED_IN_FACE_II"
        for i,kind in enumerate(("FOOD","WATER","REST","EDUCATION","HEALING","SHELTER","MORAL_SUPPORT","COMMUNITY_CARE")):
            for accepted in (False,True):
                for returns in (False,True):
                    subject=f"r15_{i}_{int(accepted)}_{int(returns)}"
                    w.register_player(subject,display_name=subject)
                    gift=w.manifest_unbounded_royal_good("king",subject,good_kind=kind,requested_units=1,recipient_accepts=accepted,purpose="controlled reciprocal care probe")
                    assert gift["granted_units"]==int(accepted) and gift["baseline_dignity"]
                    chain=w.ignite_love_chain_reaction("king",subject,recipient_freely_chooses_to_give=returns,intended_next_good="voluntary care in simulation")
                    assert chain["next_gift_required"] is False and chain["repayment_to_king_required"] is False
                    assert chain["dependency_on_king_created"] is False and chain["cult_created"] is False
                    assert chain["status"]==("LOVE_CHAIN_REACTION_FREELY_CONTINUED" if returns else "LOVE_CHAIN_REACTION_NOT_FORCED")
                    observations.append({"gift":gift,"chain":chain,"choice":returns})
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    t=Tether({"a":Account(80,40,100),"b":Account(20,10,100),"c":Account(50,20,100)})
    def open_link(i="l",a="a",b="b",ca=True,cb=True,comp=True,ttl=8,budget=25,rate=10):
        return t.open(i,a,b,consent_a=ca,consent_b=cb,compatible=comp,ttl=ttl,budget=budget,rate=rate)
    def send(e,d="a",r="b",n=100,cd=True,cr=True,h=True,c=True,i="l"):
        return t.transfer(i,e,d,r,requested=n,consent_donor=cd,consent_receiver=cr,healthy=h,compatible=c)
    check("unknown_consent_denied",not open_link(ca=None))
    check("refusal_denied",not open_link(cb=False))
    check("incompatible_denied",not open_link(comp=False))
    check("self_link_denied",not open_link(a="a",b="a"))
    check("lease_open",open_link())
    check("parallel_link_denied",not open_link("other","a","c"))
    check("rate_cap",send("e1")==10)
    check("same_tick_denied",send("e2")==0)
    t.tick(1);check("replay_denied",send("e1")==0)
    check("reciprocal_transfer",send("e3","b","a",5)==5)
    t.tick(2);check("second_forward",send("e4")==10)
    t.tick(3);check("lease_budget_exhausted",send("e5")==0)
    check("foreign_actor_denied",not t.break_link("l","c"))
    check("recipient_can_break",t.break_link("l","b"))
    check("no_transfer_after_break",send("e6")==0)
    check("new_link_requires_new_id",not open_link())
    check("new_lease",open_link("l2",budget=100))
    t.tick(4);check("refusal_breaks_lease",send("e7",cr=False,i="l2")==0 and not t.links["l2"].active)
    check("unknown_not_permission",send("e8",i="l2")==0)
    check("third_lease",open_link("l3",ttl=1))
    t.tick(5);check("expired_denied",send("e9",i="l3")==0)
    check("fourth_lease",open_link("l4"))
    check("health_failure_breaks",send("e10",h=False,i="l4")==0 and not t.links["l4"].active)
    check("conservation",sum(a.balance for a in t.accounts.values())==150)
    z=Tether({"a":Account(42,40,100),"b":Account(99,0,100)})
    check("bounded_lease",z.open("x","a","b",consent_a=True,consent_b=True,compatible=True,ttl=3,budget=20,rate=10))
    check("receiver_capacity",z.transfer("x","z1","a","b",requested=10,consent_donor=True,consent_receiver=True,healthy=True,compatible=True)==1)
    z.tick(1)
    check("donor_reserve_and_capacity",z.transfer("x","z2","a","b",requested=10,consent_donor=True,consent_receiver=True,healthy=True,compatible=True)==0 and z.accounts["a"].balance>=40)
    try: z.tick(0); raise AssertionError("stale clock accepted")
    except ValueError: checks.append("stale_clock_denied")
    for row in t.receipts+z.receipts:
        assert digest({k:v for k,v in row.items() if k!="sha256"})==row["sha256"]
    checks.append("receipt_hashes")
    g=guardian_module(Path("_demihead"))
    proposal={"schema":SCHEMA,"proposal_id":"r15-tether-simulation","consent_verified":None,"harm_reviewed":None,"reversible":True,"benefit_evidence_verified":None,"uncertainty_resolved":None,"affected_parties_reviewed":None,"stop_requested":False}
    advice=route(proposal);receipt=review(advice,g)
    assert advice["phase"]=="HOLD" and not advice["execution_permitted"] and receipt["guardian_called"]
    stop=route(dict(proposal,stop_requested=True));stop_receipt=review(stop,g)
    assert stop["phase"]=="STOP" and not stop_receipt["guardian_called"]
    report={"schema":"janus.agape.tether.exam.v1","status":"PILOT_ONLY__SCIENTIFIC_HOLD","source_blob":sha,"source_sha256":hashlib.sha256(raw).hexdigest(),"genesis_observations":observations,"ledger_checks":checks,"receipts":t.receipts+z.receipts,"guardian_advisory":advice,"guardian_receipt":receipt,"stop_receipt":stop_receipt,"run_id":os.getenv("GITHUB_RUN_ID"),"agape_head":os.getenv("AGAPE_REF"),"GS":None,"GS_delta_awarded":0,"limitations":["original GENESIS chain is deterministic controlled simulation, not natural reciprocity","TETHER is new local virtual-credit ledger, not real KEY/API/quota transfer","actual pinned Conductor and DemiHead ingress run in same runner, no live peer transport or independent authority","no new neural training in R1.5; prior exams rerun, R1.4 candidate not promoted","no welfare, real resource acceleration, production concurrency or cross-repo delivery claim"]}
    (out/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="genesis_observations"},ensure_ascii=False,indent=2))
    print("GENESIS_RECIPROCAL_OBSERVATIONS",len(observations),"TETHER_CHECKS",len(checks))

if __name__=="__main__": main()
