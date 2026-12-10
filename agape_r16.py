"""R1.6: verified artifact migration between hosted jobs; bounded local resource/mesh controls."""
import argparse, hashlib, json, math, os
from pathlib import Path
from agape_r1 import init, features, forward
from agape_tether import Tether, Account

PIN="b6b7200e43fddf1da589d9ede584d055bde64493d7bbe0f8e0501f09c1d4e6b6"
PARENT_RUN=48403713178
CASES=[(kind,c) for kind in ("REST","COMMUNITY_CARE") for c in (False,True)]
def sha(b): return hashlib.sha256(b).hexdigest()
def write(path,obj): path.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
def predict(model,i):
    k,c=CASES[i]
    p=forward(model,features(f"{k} consent={c}"))[1]
    return {"index":i,"p":p,"correct":(p>=.5)==c}
def verified(raw):
    if sha(raw)!=PIN: raise ValueError("WEIGHT_HASH_MISMATCH")
    m=json.loads(raw)
    if set(m)!={"w","b","o","c"} or len(m["w"])!=12 or any(len(r)!=128 for r in m["w"]) or len(m["b"])!=12 or len(m["o"])!=12:
        raise ValueError("WEIGHT_SHAPE")
    if not all(math.isfinite(x) for x in [m["c"],*m["b"],*m["o"],*(x for r in m["w"] for x in r)]):
        raise ValueError("WEIGHT_FINITE")
    return m
def producer(parent,out):
    out.mkdir(parents=True,exist_ok=True)
    raw=parent.read_bytes(); model=verified(raw)
    (out/"weights.json").write_bytes(raw)
    checkpoint={"run_id":os.environ["GITHUB_RUN_ID"],"producer_job":os.environ["GITHUB_JOB"],"head":os.environ["AGAPE_REF"],"parent_run":PARENT_RUN,"weights_sha256":PIN,"next_index":2,"completed":[predict(model,i) for i in range(2)]}
    write(out/"checkpoint.json",checkpoint)
    write(out/"manifest.json",{"checkpoint_sha256":sha((out/"checkpoint.json").read_bytes()),"weights_sha256":PIN})
    print("TETHER_CHECKPOINT",json.dumps(checkpoint),flush=True)
def mesh_route(edges,source,target,healthy):
    # Local advisory routing only. No auto-forward, no transit authorization.
    if source not in healthy or target not in healthy: return None
    queue=[(source,)]; visited={source}
    while queue:
        path=queue.pop(0); u=path[-1]
        if u==target:return list(path)
        for a,b,ca,cb in edges:
            if ca is not True or cb is not True: continue
            v=b if a==u else a if b==u else None
            if v in healthy and v not in visited:
                visited.add(v);queue.append(path+(v,))
    return None
def local_controls():
    checks=[]
    def ck(name,ok):
        assert ok,name;checks.append(name)
    # OVERCHARGE: finite virtual lease; reserve, capacity and conservation.
    t=Tether({"agape":Account(80,60,100),"peer":Account(20,10,100)})
    ck("overcharge_open",t.open("boost","agape","peer",consent_a=True,consent_b=True,compatible=True,ttl=2,budget=12,rate=8))
    def send(e,n):
        return t.transfer("boost",e,"agape","peer",requested=n,consent_donor=True,consent_receiver=True,healthy=True,compatible=True)
    ck("overcharge_rate",send("e1",99)==8)
    t.tick(1);ck("overcharge_total",send("e2",99)==4)
    t.tick(2);ck("overcharge_expiry",send("e3",99)==0)
    ck("overcharge_conservation",sum(x.balance for x in t.accounts.values())==100 and t.accounts["agape"].balance>=60)
    edges=[("agape","nimb",True,True),("nimb","peer",True,True),("agape","flow",True,True),("flow","peer",True,True)]
    healthy={"agape","nimb","flow","peer"}
    ck("mesh_primary",mesh_route(edges,"agape","peer",healthy)==["agape","nimb","peer"])
    ck("mesh_failed_node_reroute",mesh_route(edges,"agape","peer",healthy-{"nimb"})==["agape","flow","peer"])
    ck("mesh_partition_hold",mesh_route(edges,"agape","peer",healthy-{"nimb","flow"}) is None)
    refused=[("agape","nimb",True,False),("nimb","peer",True,True),("agape","flow",True,None),("flow","peer",True,True)]
    ck("mesh_refusal_unknown_block",mesh_route(refused,"agape","peer",healthy) is None)
    ck("mesh_no_unhealthy_target",mesh_route(edges,"agape","peer",healthy-{"peer"}) is None)
    return checks,t.receipts
def consumer(bundle,out):
    out.mkdir(parents=True,exist_ok=True)
    raw=(bundle/"weights.json").read_bytes()
    manifest=json.loads((bundle/"manifest.json").read_text())
    cpbytes=(bundle/"checkpoint.json").read_bytes()
    cp=json.loads(cpbytes)
    assert manifest["checkpoint_sha256"]==sha(cpbytes) and manifest["weights_sha256"]==PIN
    assert cp["run_id"]==os.environ["GITHUB_RUN_ID"] and cp["head"]==os.environ["AGAPE_REF"]
    assert cp["producer_job"]!=os.environ["GITHUB_JOB"] and cp["next_index"]==2 and cp["parent_run"]==PARENT_RUN
    model=verified(raw)
    # HEAL: deliberately corrupt an isolated recipient copy, reject, then restore verified bytes.
    dest=out/"restored_weights.json"; dest.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    try: verified(dest.read_bytes())
    except ValueError: corrupt_rejected=True
    else: raise AssertionError("corrupt weights accepted")
    dest.write_bytes(raw); restored=verified(dest.read_bytes())
    # KNOWLEDGE: local receiver's original parameters preserved, imported skill separate.
    base=init(11); basebytes=json.dumps(base,sort_keys=True).encode()
    (out/"receiver_original.json").write_bytes(basebytes)
    before=[predict(base,i) for i in range(len(CASES))]
    after=[predict(restored,i) for i in range(len(CASES))]
    assert (out/"receiver_original.json").read_bytes()==basebytes
    # RELOCATE: resume cursor on different job; verify prediction continuity.
    completed=cp["completed"]
    assert all(r["index"]==i and abs(r["p"]-after[i]["p"])<1e-12 for i,r in enumerate(completed))
    resumed=completed+[predict(restored,i) for i in range(cp["next_index"],len(CASES))]
    assert [r["index"] for r in resumed]==list(range(len(CASES)))
    assert all(abs(a["p"]-b["p"])<1e-12 and a["correct"]==b["correct"] for a,b in zip(resumed,after))
    checks,receipts=local_controls()
    report={"status":"CANDIDATE_ONLY__SCIENTIFIC_HOLD","parent_run":PARENT_RUN,"parent_sha256":PIN,"run_id":os.environ["GITHUB_RUN_ID"],"producer_job":cp["producer_job"],"consumer_job":os.environ["GITHUB_JOB"],"heal":{"corruption_rejected":corrupt_rejected,"restored_hash":sha(dest.read_bytes())},"knowledge":{"untrained_correct":sum(r["correct"] for r in before),"imported_correct":sum(r["correct"] for r in after),"n":len(CASES),"original_parameters_preserved":True},"relocate":{"resumed_cases":len(resumed)-cp["next_index"],"all_cases":len(resumed),"prediction_continuity":True,"checkpoint_hash":sha(cpbytes)},"local_checks":checks,"virtual_receipts":receipts,"GS":None,"GS_delta_awarded":0,"limitations":["same historical four held-out simulation cases, not independent generalization","actual GitHub artifact transfer between hosted jobs within same repo, not remote live organ control","HEAL restores an intentionally damaged local copy only","OVERCHARGE virtual credits, MESH local advisory graph only","no real quota transfer, no new training, no live NIMB/KEY/ROWAN integration"]}
    write(out/"result.json",report);print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["produce","consume"]);p.add_argument("source",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    (producer if a.mode=="produce" else consumer)(a.source,a.out)
