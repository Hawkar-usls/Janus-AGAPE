"""R3.6 one-shot public historical negative-result relay across real repository runners.
No private data, model/provider call, dispatch, production state write, or scientific admission.
Each stage writes a create-only receipt in its own isolated branch, successor reads exact Git commit.
"""
import base64,copy,hashlib,importlib.util,json,os,sys,time,urllib.request,urllib.error,urllib.parse,subprocess
from pathlib import Path
OWNER="Hawkar-usls/"
BRANCH="agape/r36-organic-symbiosis"
PATH="r36-relay/receipt.json"
TRIAL="AGAPE-R36-I0-AIFC-20261210-01"
REPOS=["janus-io-public","AIFC","Demi_Head","Janus-Fundamentum","Janus-AGAPE","Janus-Demiurge","Janus_Genesis"]
STAGES=["I0","AIFC","DEMI_HEAD","FUNDAMENTUM","AGAPE","DEMIURGE","GENESIS"]
R35="95b7c2545214f3e4d981cef656a1ba2f52d4fd910aa6cf3f507465a722871ef2"
OUT=Path("r36-output")
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def digest(x):return hashlib.sha256(canon(x)).hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
def api(path,body=None):
    req=urllib.request.Request("https://api.github.com/"+path,data=canon(body) if body is not None else None,method="PUT" if body is not None else "GET",headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","Content-Type":"application/json","User-Agent":"JANUS-R36-bounded-relay"})
    with urllib.request.urlopen(req,timeout=15) as r:return json.load(r)
def fetch(repo,ref,path,expected=None):
    item=api("repos/"+OWNER+repo+"/contents/"+urllib.parse.quote(path,safe="/")+"?ref="+urllib.parse.quote(ref,safe=""))
    raw=base64.b64decode("".join(item["content"].split()),validate=True)
    assert len(raw)==item["size"] and len(raw)<2000000
    alg=hashlib.sha256 if len(item["sha"])==64 else hashlib.sha1
    assert alg(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==item["sha"]
    if expected:assert item["sha"]==expected
    return raw,item["sha"]
def source(repo,ref,path,expected=None):
    b,blob=fetch(repo,ref,path,expected)
    return b,{"repo":OWNER+repo,"commit":ref,"path":path,"blob":blob,"sha256":sha(b)}
def module(repo,ref,path,name,expected=None):
    b,p=source(repo,ref,path,expected)
    f=OUT/(name+".py");f.write_bytes(b)
    spec=importlib.util.spec_from_file_location(name,f);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m,p
def read_upstream(i):
    repo=REPOS[i-1];deadline=time.monotonic()+300
    while True:
        try:
            head=api("repos/"+OWNER+repo+"/commits/"+urllib.parse.quote(BRANCH,safe=""))
            commit=head["sha"]
            raw,blob=fetch(repo,commit,PATH)
            rec=json.loads(raw)
            assert rec["trial"]==TRIAL and rec["index"]==i-1 and rec["stage"]==STAGES[i-1] and rec["repository"]==OWNER+repo
            assert rec["authority_delta"]==0 and rec["claim_admitted"] is False and rec["training_allowed"] is False
            assert rec["receipt_sha256"]==digest({k:v for k,v in rec.items() if k!="receipt_sha256"})
            assert head["parents"][0]["sha"]==rec["workflow_head"],"NOT_DIRECT_RECEIPT_COMMIT"
            run=api("repos/"+OWNER+repo+"/actions/runs/"+str(rec["run_id"]))
            assert run["head_sha"]==rec["workflow_head"] and run["head_branch"]==BRANCH and run["event"]=="push"
            if run["status"]=="completed":
                assert run["conclusion"]=="success","PREDECESSOR_FAILED"
                return rec,{"repo":OWNER+repo,"commit":commit,"path":PATH,"blob":blob,"sha256":sha(raw),"receipt_sha256":rec["receipt_sha256"],"run_id":rec["run_id"],"run_conclusion":"success"}
        except urllib.error.HTTPError as e:
            if e.code!=404:raise
        if time.monotonic()>deadline:raise TimeoutError("PREDECESSOR_RECEIPT_NOT_AVAILABLE")
        time.sleep(5)
def no_upgrade(payload):
    assert payload["claim_admitted"] is False and payload["training_allowed"] is False
    assert payload["physical_retrocausality_established"] is False
def stage(i,parent):
    sources=[];checks={};payload=copy.deepcopy(parent["payload"]) if parent else {}
    if i==0:
        raw,p=source("janus-meta-registry","70b4c9afdfe069835131933a45028b16ff7ef37d","registry/uap/JANUS-I0-RETRO-SHA-TRIAL-42113589660-RESULT-v1.0.json")
        sources.append(p);r=json.loads(raw);a=r["receive"]["predicted_sha256"];b=r["send"]["sent_sha256"]
        matching=256-(int(a,16)^int(b,16)).bit_count()
        assert matching==r["comparison"]["matching_bits"]==107 and a!=b and r["comparison"]["full_match"] is False
        assert r["implementation"]["actual_physical_retrocausal_channel_implemented"] is False
        payload={"trial_id":r["trial_id"],"historical_source_sha256":sha(raw),"historical_source":p,"receive_run":r["receive"]["run_id"],"send_run":r["send"]["run_id"],"matching_bits":matching,"total_bits":256,"exact_match":False,"elapsed_seconds_reported":r["comparison"]["actual_elapsed_seconds"],"new_measurement":False,"claim_admitted":False,"training_allowed":False,"physical_retrocausality_established":False}
        checks={"byte_comparison_recomputed":True,"negative_result_preserved":True,"original_run_independence_reverified":False}
    elif i==1:
        pin="e349642eba1c5d2b39b841d85ce4be0e2836761e"
        raw,p=source("AIFC",pin,"conformance/AIFC-RELEASE-GATE-v1.json");sources.append(p);gate=json.loads(raw);assert gate["status"]=="DRAFT_NOT_SATISFIED"
        front,p=module("AIFC",pin,"reference/verifier/frontier.py","aifc_frontier");sources.append(p)
        result=front.validate_candidate_generation_profile({},strongest_grade=True);assert result.ok is False
        gates=("CERTIFIED_TRIAL_CREATION","GLOBAL_TRIAL_LEDGER","EXACT_PRE_TARGET_FREEZE","POST_FREEZE_TARGET_GENERATION","PROOF_CARRYING_ENTROPY_PROFILE","MACHINE_READABLE_CAUSAL_DAG","MULTIPLICITY_ACCOUNTING","ANYTIME_VALID_EVIDENCE","EXTERNAL_FRESHNESS","WITNESS_KEY_LIFECYCLE","BYZANTINE_SAFE_QUORUM","CANONICALIZATION","FAIL_CLOSED_VERIFIER")
        summary={"schema":"janus.demihead.aifc_witness_package_summary.v1","package_id":"HISTORICAL-I0-REVIEW-"+payload["trial_id"],"package_sha256":payload["historical_source_sha256"],"trial_state":"TERMINAL","grade":"NOT_ADMITTED","mandatory_gates":{k:"UNKNOWN" for k in gates},"admitted":False,"statistical_threshold_crossed":False,"internal_adversarial_audit_pass":False,"independent_replications":0,"mechanism_established":False,"physical_retrocausality_claimed":False}
        payload["aifc_summary"]=summary;payload["aifc_release_status"]=gate["status"]
        checks={"native_frontier_missing_profile_rejected":result.code,"release_gate":gate["status"],"historical_trial_not_aifc_certified":True}
    elif i==2:
        mod,p=module("Demi_Head","3480a27f4c77eb52f88827922b0c47ed7e97b106","tools/aifc_witness_adapter.py","aifc_adapter");sources.append(p)
        s=payload["aifc_summary"];assert mod.verify_summary(s)
        cand=mod.build_candidate(s);assert mod.verify_candidate(s,cand)
        bad=copy.deepcopy(s);bad["grade"]="REPLICATED_FORWARD_NULL_INCOMPATIBILITY";bad["admitted"]=True
        assert not mod.verify_summary(bad)
        payload["demihead_candidate"]=cand
        checks={"original_adapter_replay":True,"nonpass_gates":len(cand["evidence"]["nonpass_gates"]),"forged_upgrade_rejected":True}
    elif i==3:
        c=payload["demihead_candidate"];assert c["evidence"]["grade"]=="NOT_ADMITTED" and len(c["evidence"]["nonpass_gates"])==13
        assert c["fundamentum_boundary"]["route_is_fundamentum_admission"] is False
        raw,p=source("Janus-Fundamentum","0dd8d20a4164449934b1b4a17d82c1a8204c2957","archive/nas_dovod_sha_20261031/reports/leakage_audit.json");sources.append(p);audit=json.loads(raw)
        assert audit["train_test_independence"] is False and audit["memorization_explanation_possible"] is True
        # Distinct historical leakage example, not evidence about I0 trial independence.
        payload["fundamentum_review"]={"status":"HOLD_NEW_VERIFIED_EVIDENCE_REQUIRED","aifc_candidate_sha256":c["candidate_sha256"],"missing_gate_count":len(c["evidence"]["nonpass_gates"]),"separate_negative_control":{"source_sha256":sha(raw),"duplicate_test_sequences":audit["exact_cross_split_duplicate_test_sequences"],"train_test_independence":False},"scientific_claim_admitted":False}
        checks={"candidate_nonadmission_preserved":True,"separate_archived_negative_control_read":True,"native_aifc_formal_verifier_available":False}
    elif i==4:
        ag,p=module("Janus-AGAPE","4457f1110d8d638ed54c5daf3ee72b0eba0be04b49f570b2bd58b5f580b05623","agape/conductor.py","agape_conductor");sources.append(p)
        g=payload["fundamentum_review"];assert g["scientific_claim_admitted"] is False
        proposal={"schema":ag.SCHEMA,"proposal_id":"R36-"+parent["receipt_sha256"][:20],**{k:None for k in ag.FIELDS},"affected_parties_reviewed":None,"stop_requested":False}
        proposal["benefit_evidence_verified"]=False
        advisory=ag.route(proposal);assert advisory["phase"]=="HOLD" and advisory["authority_delta"]==0 and not advisory["execution_permitted"]
        # Verify prior learned weights, without training on inadmissible historical packet.
        env=dict(os.environ);subprocess.run(["gh","run","download","48559597845","--repo",OWNER+"Janus-AGAPE","--name","agape-r35-frozen","--dir","r35-parent"],env=env,check=True,timeout=90)
        fs=list(Path("r35-parent").rglob("freeze.json"));ws=list(Path("r35-parent").rglob("weights.json"));assert len(fs)==len(ws)==1
        f=json.loads(fs[0].read_bytes());assert sha(fs[0].read_bytes())=="c8ea12202ede7c438cc49ea1cd97e8369dfe3474e77b7ad30ff7d860f79bb777"
        assert sha(ws[0].read_bytes())==f["weights_sha256"]
        weights=json.loads(ws[0].read_bytes());assert len(weights)==6
        for v in weights.values():
            m=v["model"];assert digest([m["w"],m["h"],m["o"]])==m["after_sha"]
        payload["agape_advisory"]=advisory;payload["r35_weights_sha256"]=f["weights_sha256"]
        checks={"original_conductor_hold":True,"frozen_weight_sets_verified":6,"training_rejected":True}
    elif i==5:
        assert payload["agape_advisory"]["phase"]=="HOLD"
        raw,p=source("Janus","6e7ea10c106ee385fd3fd8b628fda13a20fcce19","organism/JANUS_ORGANISM_v1.json","b5a275892c859d9f5881c143edcd26c6ce13ed87");sources.append(p)
        manifest=json.loads(raw);assert manifest["members"]["value_intelligence"]["authority"]=="ADVISORY_ONLY"
        pin="e97a09e10a75333900da36ff11e7797e9bb2fb5d"
        for n in ("conductor_organism_observation","conductor_bell_r1"):
            b,p=source("Janus-Demiurge",pin,"tools/"+n+".py");sources.append(p)
            f=OUT/"tools"/(n+".py");f.parent.mkdir(exist_ok=True);f.write_bytes(b)
        sys.path.insert(0,str(OUT.resolve()))
        from tools import conductor_bell_r1 as bell
        ring=bell.ring(manifest["members"]);assert ring["value_intelligence"]["workflow"]=="agape-conductor.yml"
        # Advisory record only; no actual task dispatch or resource use.
        payload["demiurge_plan"]={"status":"HOLD_RESEARCH_REVIEW_ONLY","input_advisory_sha256":digest(payload["agape_advisory"]),"genesis_target":ring["simulation_habitat"]["repository"],"dispatch_authorized":False,"paid_allowed":False,"authority_delta":0}
        checks={"original_bell_ring":True,"agape_specialized_node":True,"dispatch_count":0}
    elif i==6:
        assert payload["demiurge_plan"]["dispatch_authorized"] is False
        pin="edd8960931c2ef8313728b30e4b5c4284b04545b";root=OUT/"genesis"
        for path in ("tools/verify_habitat_pc_independence_contract_v1.py","protocol/JANUS_HABITAT_PC_INDEPENDENCE_CONTRACT-v1.0.json"):
            b,p=source("Janus_Genesis",pin,path);sources.append(p);f=root/path;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
        log=subprocess.run([sys.executable,"tools/verify_habitat_pc_independence_contract_v1.py"],cwd=root,check=True,capture_output=True,text=True,timeout=30).stdout
        assert "JANUS_HABITAT_PC_INDEPENDENCE_CONTRACT=PASS" in log
        # Separate experimental context, not HOME mutation or native resident execution.
        journal={}
        def consume(event_id,packet):
            h=digest(packet)
            if event_id in journal:return "IDEMPOTENT" if journal[event_id]==h else "HOLD_RECONCILE"
            journal[event_id]=h;return "RECORDED_HOLD"
        assert consume(TRIAL,payload)=="RECORDED_HOLD"
        assert consume(TRIAL,payload)=="IDEMPOTENT"
        bad=copy.deepcopy(payload);bad["claim_admitted"]=True
        assert consume(TRIAL,bad)=="HOLD_RECONCILE"
        payload["genesis_receipt"]={"status":"EXPERIMENTAL_JOURNAL_HOLD","received_payload_sha256":journal[TRIAL],"native_home_mutated":False,"native_agent_executed":False,"training_allowed":False}
        checks={"native_cloud_contract":True,"experimental_duplicate_rejected":True,"conflicting_replay_held":True,"home_write":False}
    no_upgrade(payload)
    return payload,checks,sources
def main():
    i=int(os.environ["R36_STAGE"]);repo=OWNER+REPOS[i]
    assert os.environ["GITHUB_REPOSITORY"].lower()==repo.lower() and os.environ["GITHUB_REF"]=="refs/heads/"+BRANCH
    OUT.mkdir(exist_ok=True)
    parent,edge=read_upstream(i) if i else (None,None)
    payload,checks,sources=stage(i,parent)
    rec={"schema":"janus.agape.r36.relay_receipt.v1","trial":TRIAL,"index":i,"stage":STAGES[i],"repository":repo,"workflow_head":os.environ["GITHUB_SHA"],"run_id":int(os.environ["GITHUB_RUN_ID"]),"input_edge":edge,"payload":payload,"payload_sha256":digest(payload),"source_pins":sources,"checks":checks,"authority_delta":0,"claim_admitted":False,"training_allowed":False}
    rec["receipt_sha256"]=digest(rec);raw=json.dumps(rec,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).encode()+b"\n"
    (OUT/"receipt.json").write_bytes(raw)
    # Only own branch and unique path; create-only API (no existing blob SHA).
    response=api("repos/"+repo+"/contents/"+PATH,{"message":"R3.6 "+STAGES[i]+" append-only relay receipt","content":base64.b64encode(raw).decode(),"branch":BRANCH})
    commit=response["commit"]["sha"]
    back,blob=fetch(REPOS[i],commit,PATH);assert back==raw
    print("R36_RECEIPT",json.dumps({"stage":STAGES[i],"run_id":rec["run_id"],"commit":commit,"blob":blob,"sha256":sha(raw),"receipt_sha256":rec["receipt_sha256"],"input_edge":edge,"checks":checks},sort_keys=True))
if __name__=="__main__":main()
