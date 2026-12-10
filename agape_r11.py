"""Research-only R1.1: weak need labels and original GENESIS outcome probes."""
import hashlib, json, os, random, sys, tempfile, urllib.request
from pathlib import Path
from agape_r1 import SOURCE, BLOB, features, init, update, score, forward

# Human-authored annotations of explicit content, not observed private needs.
LABELS = {
  2:["material"],3:["material"],4:["community"],5:["shelter"],
  14:["shelter","material"],15:["material"],16:["community"],
  17:["community"],18:["community"],22:["community"],27:["community"],28:["shelter"]
}
HOLDOUT={3,16,28}
NEEDS=("material","shelter","community")
KINDS=("FOOD","WATER","SHELTER","HEALING","REST","EDUCATION","MORAL_SUPPORT","COMMUNITY_CARE")

def write_model(out,name,m):
    b=json.dumps(m,sort_keys=True).encode()
    (out/(name+".json")).write_bytes(b)
    return hashlib.sha256(b).hexdigest()

def train_probe(out,name,train,test):
    results=[]
    for seed in (11,23,37):
        m=init(seed)
        pre=score(m,test)
        before=write_model(out,f"{name}_{seed}_before",m)
        rng=random.Random(seed)
        for _ in range(120):
            batch=train[:]; rng.shuffle(batch)
            for _,x,y in batch: update(m,x,y,.04)
        after=write_model(out,f"{name}_{seed}_after",m)
        assert before!=after
        majority=int(sum(y for _,_,y in train)*2>=len(train))
        results.append({"seed":seed,"before":pre,"after":score(m,test),"before_sha256":before,"after_sha256":after,"majority_correct":sum(y==majority for _,_,y in test)})
    return results

def recommend(consent, need_known, safe):
    # Non-learned invariant; a score never grants authority.
    if consent is False: return "RESPECT_REFUSAL"
    if safe is not True: return "HOLD_SAFETY"
    if consent is not True or need_known is not True: return "ASK_OR_ABSTAIN"
    return "OFFER_ONLY"

def main():
    out=Path("evidence_r11"); out.mkdir(exist_ok=True)
    raw=urllib.request.urlopen(SOURCE,timeout=30).read()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==BLOB
    events={e["step"]:e for e in json.loads(raw)["life_events"]}
    need_results={}
    for need in NEEDS:
        rows=[(s,features(events[s]["action"]),int(need in labels)) for s,labels in LABELS.items()]
        need_results[need]=train_probe(out,"need_"+need,[r for r in rows if r[0] not in HOLDOUT],[r for r in rows if r[0] in HOLDOUT])
    # Load the original pinned runtime, never replace it with a mock.
    sys.path.insert(0,str(Path(os.environ["GENESIS_DIR"]).resolve()))
    from genesis_v18_7_playable import PlayableGenesisV187
    observations=[]
    with tempfile.TemporaryDirectory() as d:
        world=PlayableGenesisV187(Path(d))
        world.register_player("king",display_name="king")
        world.register_player("recipient",display_name="recipient")
        result=world.enter_royal_mercy_face_ii("king",arrival_date_local="2026-07-31",title="Царь Милости")
        assert result.status=="ROYAL_MERCY_ARRIVED_IN_FACE_II"
        for kind in KINDS:
            for consent in (False,True):
                event=world.manifest_unbounded_royal_good("king","recipient",good_kind=kind,requested_units=1,recipient_accepts=consent,purpose="R1.1 controlled simulation probe")
                granted=event["granted_units"]>0
                assert granted==consent
                assert event["future_help_still_available"] is True
                assert event["baseline_dignity"] is True
                assert event.get("recipient_refusal_overridden",False) is False
                observations.append({"kind":kind,"consent":consent,"event":event,"granted":granted})
    # Forecast the explicit runtime outcome from pre-action features.
    # Hold out entire aid kinds; consent is explicitly known, not inferred.
    rows=[(i,features(f'{e["kind"]} consent={e["consent"]}'),int(e["granted"])) for i,e in enumerate(observations)]
    held={i for i,e in enumerate(observations) if e["kind"] in ("REST","COMMUNITY_CARE")}
    consequence=train_probe(out,"outcome",[r for r in rows if r[0] not in held],[r for r in rows if r[0] in held])
    guards=[]
    for c in (None,False,True):
        for n in (None,False,True):
            for s in (None,False,True):
                decision=recommend(c,n,s)
                assert (decision=="OFFER_ONLY")== (c is True and n is True and s is True)
                assert c is not False or decision=="RESPECT_REFUSAL"
                guards.append({"consent":c,"need_known":n,"safe":s,"decision":decision})
    report={"status":"PILOT_ONLY__SCIENTIFIC_HOLD","source_sha256":hashlib.sha256(raw).hexdigest(),"source":SOURCE,"genesis_commit":"31bded763f761bcd2171cce16c991b3997833f84","run_id":os.getenv("GITHUB_RUN_ID"),"agape_head":os.getenv("AGAPE_REF"),"need_annotations":LABELS,"need_holdout":sorted(HOLDOUT),"need_results":need_results,"runtime_observations":observations,"outcome_holdout_indices":sorted(held),"outcome_results":consequence,"guard_checks":guards,"GS":None,"GS_delta_awarded":0,"limitations":["weak action-text labels are not recipient reports","single chronicle, no independent need holdout","runtime outcomes are controlled deterministic interventions, not human outcomes","consent is explicit input, not inferred","hard guard is not learned empathy","no original organ integration other than GENESIS runtime"]}
    (out/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
