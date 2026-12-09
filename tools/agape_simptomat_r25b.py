"""R2.5B real chronological evidence admission audit.
No fitting, no synthetic labels, no network except read-only GitHub.
"""
import base64, collections, datetime as dt, hashlib, importlib.util, json, os, pathlib, re, subprocess, time

OUT=pathlib.Path("r25b-evidence")
DEMI="Hawkar-usls/Janus-Demiurge"
LAPIS="Hawkar-usls/janus-lapis"
META="Hawkar-usls/janus-meta-registry"
HISTORY="c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
SENDER="1487cf08ba7d8b13e0c3b21b2e987dba2ead253f"
NATIVE="f384fe8a3c067d2be3c73352c71e399a2629a362"
REGISTRY="bd14a21b0d1c078108b83ad0559a9c9381be9c14"
R22="JANUS-AGAPE-SIMPTOMAT-R2.2-AUTONOMOUS-KNOWLEDGE-FORAGING-2026-12-10-v1.0.json"
R24="JANUS-AGAPE-SIMPTOMAT-R2.4-PREDICTIVE-KNOWLEDGE-METABOLISM-2026-12-10-v1.0.json"
R24_RESULT="JANUS-AGAPE-SIMPTOMAT-R2.4-PREDICTIVE-KNOWLEDGE-METABOLISM-RESULT-2026-12-10-v1.0.json"
R25A="JANUS-AGAPE-SIMPTOMAT-R2.5A-ANTICIPATORY-ROUTE-FORECAST-RESULT-2026-12-10-v1.0.json"
def sha(b): return hashlib.sha256(b).hexdigest()
def gh(path):
    return json.loads(subprocess.check_output(["gh","api",path],timeout=60))
def get(repo,path,ref):
    j=gh(f"repos/{repo}/contents/{path}?ref={ref}")
    b=base64.b64decode(j["content"])
    algo=hashlib.sha256 if len(j["sha"])==64 else hashlib.sha1
    if algo(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=j["sha"]: raise ValueError("GIT_BLOB_HASH")
    return b
def obj(repo,path,ref): return json.loads(get(repo,path,ref))
def dump(name,data):
    b=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    (OUT/name).write_bytes(b); return sha(b)
def load_native(name,path):
    p=OUT/(name+".py")
    p.write_bytes(get(DEMI,path,NATIVE))
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m,sha(p.read_bytes())
def parse_time(x):
    t=dt.datetime.fromisoformat(x.replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("TIMESTAMP_ZONE")
    return t
def run(repo,rid):
    q=gh(f"repos/{repo}/actions/runs/{rid}")
    assert q["id"]==rid and q["repository"]["full_name"]==repo
    return {k:q.get(k) for k in ("id","head_sha","status","conclusion","created_at","run_started_at","updated_at","html_url")}
def success(r):
    return r["status"]=="completed" and r["conclusion"]=="success"
def normalize(url):
    m=re.fullmatch(r"(?:https://arxiv.org/abs/)?(\d{4}\.\d+)(?:v\d+)?",url)
    return m.group(1) if m else None
def main():
    OUT.mkdir(exist_ok=True);start=time.perf_counter()
    beetle,beetle_sha=load_native("native_beetle","tools/beetle_runtime_consumer.py")
    nimb,nimb_sha=load_native("native_nimb","janus_model/extensions/temporal_address.py")
    root=pathlib.Path("beetle-history")
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==HISTORY
    mirror="data/beetle-state/mirrors"
    dirs=gh(f"repos/{LAPIS}/contents/{mirror}?ref={SENDER}")
    queues={};all_ids=set();total=0;queue_rows=[];missing_manifests=[];mirror_count=0
    for d in sorted(dirs,key=lambda x:x["path"]):
        if d["type"]!="dir":continue
        mirror_count+=1
        listing=gh(f"repos/{LAPIS}/contents/{d['path']}?ref={SENDER}")
        if not any(e["name"]=="delivery.json" and e["type"]=="file" for e in listing):
            missing_manifests.append({"mirror":d["name"],"status":"UNKNOWN_NO_DELIVERY_MANIFEST","directory_entries":[e["name"] for e in listing]})
            continue
        p=d["path"]+"/delivery.json"
        raw=get(LAPIS,p,SENDER);q=json.loads(raw)
        entries=q["entries"];target=q["target_repository"]
        assert q["schema"]=="janus.beetle.delivery_queue.v1"
        assert d["name"]==target.replace("/","__") and q["next_sequence"]==len(entries)+1
        assert target not in queues
        seen=set()
        for i,e in enumerate(entries,1):
            assert e["sequence"]==i and re.fullmatch("[0-9a-f]{20}",e["batch_id"])
            assert re.fullmatch("[0-9a-f]{64}",e["sha256"]) and e["batch_id"] not in seen
            parse_time(e["created_at"])
            seen.add(e["batch_id"]);all_ids.add(e["batch_id"])
            queue_rows.append({"target":target,**{k:e[k] for k in ("sequence","batch_id","sha256","created_at")},"label":None})
        queues[target]={"entries":len(entries),"manifest_sha256":sha(raw),"first":entries[0]["created_at"] if entries else None,"last":entries[-1]["created_at"] if entries else None}
        total+=len(entries)
    queue_hash=dump("sender_queue_rows.json",queue_rows)
    inbox=root/"data/beetle-inbox";rt=root/"data/beetle-runtime"
    ack=json.loads((inbox/"ACK.json").read_bytes());cursor=json.loads((rt/"PROCESSING_ACK.json").read_bytes())
    manifest=obj(LAPIS,mirror+"/Hawkar-usls__Janus-Demiurge/delivery.json",SENDER)
    delivered=beetle.validate_queue(manifest,ack)
    assert cursor["last_sequence"]==108 and cursor["status"]==beetle.STATUS
    assert cursor["processor_sha256"]==beetle_sha
    triage=[];parent=cursor["last_sequence"]
    for entry in delivered[:parent]:
        bid=entry["batch_id"];name=bid+".json"
        raw=(inbox/"batches"/name).read_bytes()
        result=(rt/"results"/name).read_bytes();receipt=(rt/"receipts"/name).read_bytes()
        a=json.loads(receipt);b=json.loads(result)
        assert sha(raw)==entry["sha256"]==a["input_sha256"]==b["input_sha256"]
        assert sha(result)==a["result_sha256"] and a["sequence"]==b["sequence"]==entry["sequence"]
        assert a["batch_id"]==b["batch_id"]==bid and a["authority_delta"]==0
        assert a["status"]==b["status"]==beetle.STATUS
        assert a["processor_sha256"]==b["processor_sha256"]==beetle_sha
        assert beetle.triage(json.loads(raw),entry,beetle_sha)==b
        triage.append({"batch_id":bid,"sequence":entry["sequence"],"source_queue_created_at":entry["created_at"],
                       "input_sha256":sha(raw),"result_sha256":sha(result),"receipt_sha256":sha(receipt),
                       "items":len(b["items"]),"routes":len(b["research_routes"]),
                       "level":"HASH_BOUND_TRIAGE_NOT_BENEFIT","label":None})
    assert len(triage)==108 and triage[-1]["receipt_sha256"]==cursor["receipt_sha256"] and triage[-1]["batch_id"]==cursor["batch_id"]
    triage_hash=dump("triage_observations.json",triage)
    r22=obj(META,R22,REGISTRY);r24=obj(META,R24,REGISTRY);r24r=obj(META,R24_RESULT,REGISTRY);r25a=obj(META,R25A,REGISTRY)
    assert r22["revision"]=="R2.2" and r24["revision"]=="R2.4" and r24r["revision"]=="R2.4"
    assert r25a["revision"]=="R2.5A" and r25a["promoted"] is False
    chosen={normalize(s) for s in r24["sources"]};assert None not in chosen and len(chosen)==3
    scout=run(r22["scout"]["repo"],r22["scout"]["run"])
    assert success(scout)
    consumers={q["repo"]:q for q in r24r["results"]}
    chains=[]
    for rec in r22["receivers"]:
        repo=rec["repo"];recv=run(repo,rec["run"]);target=consumers[repo];adopt=run(repo,target["run"])
        assert success(recv) and success(adopt)
        assert rec["report"]["source_run"]==scout["id"]
        assert rec["report"]["source_sha256"]==r22["scout"]["report"]["candidate_sha256"]
        assert target["report"]["run_id"]==str(adopt["id"])
        assert target["report"]["promoted"] is False
        chronological=(parse_time(scout["updated_at"])<=parse_time(recv["run_started_at"] or recv["created_at"])
                       and parse_time(recv["updated_at"])<=parse_time(adopt["run_started_at"] or adopt["created_at"]))
        for item in rec["report"]["source_checks"]:
            identity=item["source_identity"]=="MATCH"
            used=normalize(item["url"]) in chosen and identity
            chains.append({"repo":repo,"candidate_id":item["candidate_id"],"url":item["url"],"source_identity":item["source_identity"],
              "landing_page_sha256":item["landing_page_sha256"],"source_packet_sha256":rec["report"]["source_sha256"],
              "scout":scout,"receiver":recv,"downstream_run":adopt if used else None,
              "chronological_run_order":chronological if used else None,
              "level":"METHOD_ADOPTED_NOT_CAUSAL" if used else "SOURCE_IDENTITY_MATCH_NOT_BENEFIT" if identity else "UNKNOWN",
              "downstream_scope":"synthetic R2.4 benchmark; source-inspired method, not isolated causal contrast" if used else None,
              "paired_real_task_outcome":None,"causal_utility_label":None,"training_admitted":False})
    chain_hash=dump("source_to_experiment_chains.json",chains)
    # Original TETHER contract, not a delivery or budget reservation claim.
    ap=obj("Hawkar-usls/Janus-AGAPE",".janus/AGAPE_SIMPTOMAT_TETHER.json","9acd0415e31836ce7f6e885b84aa0dc88e87b1c07dad47acee725add77e9d412")
    sp=obj("Hawkar-usls/Simptomat",".janus/AGAPE_SIMPTOMAT_TETHER.json","3eef9b178f03802458de70fc3cd4d65d9d451c80")
    assert ap==sp and ap["authority"]["paid_resources"] is False and ap["authority"]["automatic_weight_promotion"] is False
    report={"schema":"janus.r25b.causal_admission.v1","repo":os.getenv("GITHUB_REPOSITORY"),"run_id":os.getenv("GITHUB_RUN_ID"),
      "sender_pin":SENDER,"consumer_pin":HISTORY,"registry_pin":REGISTRY,"native_beetle_sha256":beetle_sha,"native_nimb_sha256":nimb_sha,
      "sender_destinations":len(queues),"sender_mirrors_observed":mirror_count,"missing_delivery_manifests":missing_manifests,"sender_queue_entries":total,"unique_batch_ids":len(all_ids),"queue_manifests":queues,"queue_rows_sha256":queue_hash,
      "demiurge_verified_triage_batches":len(triage),"triaged_items":sum(q["items"] for q in triage),"research_routes":sum(q["routes"] for q in triage),"triage_sha256":triage_hash,
      "source_identity_links":sum(c["source_identity"]=="MATCH" for c in chains),"method_adoption_links":sum(c["level"]=="METHOD_ADOPTED_NOT_CAUSAL" for c in chains),
      "chronological_adoption_links":sum(c["chronological_run_order"] is True for c in chains),"unique_adopted_source_ids":len({normalize(c["url"]) for c in chains if c["level"]=="METHOD_ADOPTED_NOT_CAUSAL"}),
      "chain_sha256":chain_hash,"qualified_real_paired_outcomes":0,"admitted_training_rows":0,"unknown_utility_labels":len(chains),
      "r25a_holdout_reused_for_training":False,"neural_training_executed":False,"new_weights":0,"production_weights_changed":False,
      "tether_contract_match":True,"tether_live_delivery":False,"paid_calls":0,"key_rowan_live_reservation":False,
      "independent_ego_snap_executed":False,"gs_delta_awarded":0,"scientific_status":"HOLD",
      "limitations":["Queue rows are addressed batches, not confirmed delivery or independent tasks.","Triage and source identity cannot demonstrate causal benefit.","No eligible real paired outcome in examined records; absence is not a negative utility label.","Two repository runs share evidence and code; not independent SNAP.","Only original BEETLE replay and NIMB local journal executed; TETHER contract verified, other organs pending live integration."]}
    # NIMB records evidence snapshots, not neural checkpoints or improvement.
    l=nimb.Ledger();g=l.append("GENESIS","r25b-queue-observed",{"parents":[],"checkpoint_sha256":queue_hash,"evidence_sha256":queue_hash,"outcome":"OBSERVED"})
    t=l.append("ADVANCE","r25b-triage-observed",{"parents":[g["id"]],"checkpoint_sha256":triage_hash,"evidence_sha256":triage_hash,"outcome":"OBSERVED"})
    l.append("ADVANCE","r25b-source-chains-observed",{"parents":[t["id"]],"checkpoint_sha256":chain_hash,"evidence_sha256":chain_hash,"outcome":"OBSERVED"})
    dump("nimb_evidence_journal.json",l.document());assert nimb.load(OUT/"nimb_evidence_journal.json",l.tip).document()==l.document()
    report["nimb_replay"]=True;report["nimb_tip"]=l.tip;report["seconds"]=time.perf_counter()-start
    dump("result.json",report)
    print("R25B_RESULT",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
