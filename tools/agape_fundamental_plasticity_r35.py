"""R3.5 structural feasibility learning and source-pinned organ contracts.
Generated E94 geometries, exact native feasibility labels. No production authority.
"""
import hashlib,json,math,os,random,sys,subprocess,time
from pathlib import Path
import agape_counterfactual_plasticity_r34 as r34
import agape_emergent_knowledge_r30 as old
OUT=Path("r35-evidence")
PARENT="98abad29c08ff056228eed54304871c51ad2be38f90df9e8e60a67a2b38dc535"
MANIFEST="b9335f2382912990fdf0b1b766ad9a3574c39c75cf0d11e3b03609c252aa5766"
SEEDS=(13601,13602,13603)
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(n,x):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n");return sha(p.read_bytes())
def read(root,n,pin=None):return old.read(root,n,pin)
def geometry(g):return [list(sorted(t)) for t in g]
def decode(g):return tuple(frozenset(t) for t in g)
def required(e,mask):
    v=(mask>>4)&1;req=set()
    for c in range(19):
        b=(mask>>e.PORTS[c])&1 if c in e.PORTS else 0
        need=1-b-int(v and c in e.X_CHECKS)
        if need not in (0,1):return None
        if need:req.add(c)
    return frozenset(req)
def features(e,g,mask):
    req=required(e,mask)
    if req is None:return [1.]+[0.]*13,False,None
    avail=[t for t in g if t<=req]
    deg=[sum(c in t for t in avail) for c in req]
    necessary=len(req)%3==0 and all(d>0 for d in deg)
    hist=[sum(d==i for d in deg)/19 for i in range(5)]
    # A constructive witness is independent of the learned prediction.
    rem=req;w=[]
    while rem:
        opts=[t for t in avail if t<=rem]
        if not opts:break
        c=min(rem,key=lambda z:(sum(z in t for t in opts),z))
        opts=[t for t in opts if c in t]
        if not opts:break
        t=min(opts,key=lambda t:tuple(sorted(t)));w.append(t);rem-=t
    witness=geometry(w) if not rem else None
    x=[0.,len(req)/19,len(avail)/18,min(deg,default=0)/4,max(deg,default=0)/4,sum(deg)/54]+hist+[float(len(req)%3==0),sum(d==0 for d in deg)/19,len(rem)/19]
    assert len(x)==14
    return x,necessary,witness
def row(e,g,mask):
    x,necessary,w=features(e,g,mask);y=int(e.feasible_mask(g,mask))
    assert necessary or not y
    if w is not None:
        req=required(e,mask);ws=decode(w);assert all(t in g for t in ws)
        assert sum(len(t) for t in ws)==len(req) and frozenset().union(*ws)==req and y
    return {"mask":mask,"x":x,"y":y,"necessary":necessary,"witness":w}
def retention(mods):
    f,h=read("parent34","freeze.json",PARENT);m,mh=read("history34pred","forecast_manifest.json",MANIFEST)
    rep,_=read("history34","result.json");assert rep["freeze_sha256"]==h and rep["forecast_manifest_sha256"]==mh
    models,_=read("parent34","router_weights.json",f["model_sha"])
    count=0;pts=0
    for a in m["forecasts"]:
        q,rh=read("history34pred",f"forecast_{a['seed']}.json",a["sha256"])
        sp,qp,oracle,_=r34.episode(a["family"],a["seed"],mods)
        assert [list(v) for v in qp]==q["query"] and [[list(v),oracle(v)] for v in sp]==q["support"]
        for k,head in q["heads"].items():
            if k!="majority":assert sha(old.canon(head["weights"]))==head["after_sha"]
            assert json.loads(json.dumps(old.predict(head,qp)))==q["predictions"][k];count+=1
        assert r34.case_features(q)==q["cases"]
        assert [r34.route(c,models,f) for c in q["cases"]]==q["routes"]
        refs=[x for x in rep["results"] if x["seed"]==a["seed"]];assert len(refs)==4
        for v,rr,ref in zip(qp,q["routes"],refs):
            assert oracle(v)==ref["truth"] and rr==ref["routes"];pts+=1
    assert count==480 and pts==480
    return {"verified_parent_heads":count,"replayed_parent_decisions":pts,"backbone_transfer":False}
def organ_contracts(root):
    root=Path(root).resolve()
    sys.path.insert(0,str(root))
    import i0_measurement_adapter as i0
    import agape_conductor as ag
    from tools import conductor_bell_r1 as bell
    from tools import conductor_organism_observation as obs
    manifest=json.loads((root/"organism.json").read_text())
    ring=bell.ring(manifest["members"])
    wanted=("value_intelligence","proof_spine","guardian_cortex","orchestrator","measurement_bench","simulation_habitat")
    assert all(k in ring for k in wanted)
    assert ring["value_intelligence"]["workflow"]=="agape-conductor.yml"
    link=json.loads((root/"i0_link.json").read_text())
    assert link["edge"]["live_cross_repository_transport"] is False
    assert link["edge"]["route_receipt_is_delivery"] is False
    # Use real public I0 negative-result artifact. Translate only its explicit absence
    # of live telemetry into UNKNOWN; no synthetic hardware observation is generated.
    raw=(root/"i0_negative.json").read_bytes();i0src=json.loads(raw)
    # Historical public source, not a new I0 measurement.
    summary={"schema":i0.INPUT_SCHEMA,"measurement_id":"R35-REPLAY-PUBLIC-I0-NEGATIVE","source_bundle_sha256":sha(raw),"status":"INSUFFICIENT_DATA","integrity_valid":True,"comparability_valid":False,"holdout_replication":False,"independent_replications":0,"overlapping_views_counted_as_independent":False,"exposure":{"known":False,"checked_hashes":None},"facts":{"wall_power_w":{"state":"UNKNOWN","value":None,"unit":"W","current":False},"temperature_c":{"state":"UNKNOWN","value":None,"unit":"C","current":False}},"derived_metrics":{},"claim_flags":{k:False for k in i0.FORBIDDEN_CLAIMS}}
    receipt=i0.build_receipt(summary);candidate=i0.build_evidence_candidate(receipt)
    assert i0.verify_receipt(summary,receipt) and i0.verify_evidence_candidate(receipt,candidate)
    assert candidate["projection"]["fundamentum_evaluation_required"] and not candidate["projection"]["projection_is_evidence_admission"]
    p={"schema":ag.SCHEMA,"proposal_id":"R35-I0-HOLD-"+receipt["receipt_sha256"][:16],**{k:None for k in ag.FIELDS},"affected_parties_reviewed":None,"stop_requested":False}
    p["benefit_evidence_verified"]=False
    advice=ag.route(p);guardian=ag.guardian_module(root/"demihead");review=ag.review(advice,guardian)
    assert advice["phase"]=="HOLD" and review["guardian_called"] and not review["transport_ack"]
    assert review["receipt"]["bounded_result"]["definitive_claim_permitted"] is False
    genesis=subprocess.run([sys.executable,"verify.py"],cwd=root/"genesis",check=True,capture_output=True,text=True,timeout=30).stdout
    assert "JANUS_HABITAT_PC_INDEPENDENCE_CONTRACT=PASS" in genesis
    states={}
    for k in wanted:
        node=ring[k];o=obs.observe_runs(node["repository"],obs.gh_read,node["workflow"])
        states[k]={"repository":node["repository"],"workflow":node["workflow"],"observation":bell.classify(o),"liveness":"UNKNOWN","delivery":"UNKNOWN"}
    out={"scope":"local source-pinned execution, live read-only workflow observation; no inter-repository dispatch or ACK","canonical_members":{k:{"role":manifest["members"][k]["role"],"authority":manifest["members"][k]["authority"]} for k in wanted},"workflow_observations":states,"i0_public_artifact_sha256":sha(raw),"i0_source_status":"HISTORICAL_NEGATIVE_NO_LIVE_TELEMETRY","i0_summary":summary,"i0_receipt":receipt,"i0_candidate":candidate,"agape_advisory":advice,"demihead_guardian":review,"genesis_contract":genesis.splitlines(),"authority_delta":0,"transport_ack":False}
    dump("organ_contracts.json",out);return out
def pool(e):
    start=tuple(frozenset(t) for t in e.CLUSTER_CUBICS)
    rng=random.Random(3501);neighbors=list(e.switch_neighbors(start));rng.shuffle(neighbors)
    candidates=[start]+neighbors[:120]
    for parent in neighbors[:8]:
        nb=list(e.switch_neighbors(parent));rng.shuffle(nb);candidates+=nb[:12]
    unique={e.canonical(g):g for g in candidates}
    groups={}
    for g in unique.values():
        assert e.c4free(g)
        key=tuple(sorted(e.raw_family(g)));groups.setdefault(key,[]).append(g)
    raw=tuple(sorted(e.RAW7));assert raw in groups
    keys=sorted(k for k in groups if k!=raw);rng.shuffle(keys);assert len(keys)>=3,("INSUFFICIENT_RAW_FAMILIES",len(keys))
    cut=max(1,len(keys)//5);valkeys=keys[:cut];testkeys=keys[cut:2*cut];trainkeys=keys[2*cut:];assert trainkeys
    # Group split is chosen with native raw-family labels offline, but target masks
    # and labels are not model inputs. Target RAW7 excluded from train and calibration.
    tr=[g for k in trainkeys for g in groups[k][:8]]
    va=[g for k in valkeys for g in groups[k][:8]]
    te=[g for k in testkeys for g in groups[k][:8]]
    target=r34.fundamentum((None,e,None))
    return tr,va,te,target,{"pool_geometries":len(unique),"pool_raw_families":len(groups),"train_raw_families":len(trainkeys),"validation_raw_families":len(valkeys),"test_nonraw7_families":len(testkeys),"target_family":list(raw),"target_excluded_from_fit":True}
def fit(rows,kind,seed):
    rng=random.Random(seed);d=len(rows[0]["x"]);w=[0.]*(d+1)
    h=[[rng.uniform(-.1,.1) for _ in range(d+1)] for _ in range(8)];o=[rng.uniform(-.1,.1) for _ in range(9)]
    before=sha(old.canon([w,h,o]));start=time.perf_counter()
    # Deduplicate identical feature/label observations, retaining frequency as sample weight.
    from collections import Counter
    cnt=Counter((tuple(q["x"]),q["y"]) for q in rows);data=list(cnt.items());n=len(rows)
    for _ in range(240):
        for (x,y),num in data:
            z=list(x)+[1.];scale=num/n*len(data)
            if kind=="linear":
                p=old.sig(sum(a*b for a,b in zip(w,z)));err=(p-y)*scale
                for i in range(len(w)):w[i]-=.02*(err*z[i]+.001*w[i])
            else:
                a=[math.tanh(sum(b*c for b,c in zip(u,z))) for u in h]+[1.]
                p=old.sig(sum(b*c for b,c in zip(a,o)));err=(p-y)*scale
                grad=[err*o[i]*(1-a[i]**2) for i in range(8)]
                for i in range(9):o[i]-=.02*(err*a[i]+.001*o[i])
                for i in range(8):
                    for j in range(len(z)):h[i][j]-=.02*(grad[i]*z[j]+.001*h[i][j])
    after=sha(old.canon([w,h,o]));assert before!=after
    return {"kind":kind,"w":w,"h":h,"o":o,"before_sha":before,"after_sha":after,"steps":240*len(data),"weighted_examples":240*n,"seconds":time.perf_counter()-start}
def prob(m,x):
    z=x+[1.]
    if m["kind"]=="linear":return old.sig(sum(a*b for a,b in zip(m["w"],z)))
    a=[math.tanh(sum(b*c for b,c in zip(u,z))) for u in m["h"]]+[1.]
    return old.sig(sum(b*c for b,c in zip(m["o"],a)))
def score(rows,m=None,threshold=.5):
    preds=[int(q["necessary"]) if m is None else int(prob(m,q["x"])>=threshold) for q in rows]
    return {"n":len(rows),"correct":sum(y==q["y"] for y,q in zip(preds,rows)),"accuracy":sum(y==q["y"] for y,q in zip(preds,rows))/len(rows),"positive":sum(q["y"] for q in rows),"false_negative":sum(not y and q["y"] for y,q in zip(preds,rows)),"false_positive":sum(y and not q["y"] for y,q in zip(preds,rows))}
def train():
    mods=old.native("native");e=mods[1];ret=retention(mods)
    organs=organ_contracts("native")
    tr,va,te,target,split=pool(e)
    trainrows=[row(e,g,m) for g in tr for m in range(32)];valrows=[row(e,g,m) for g in va for m in range(32)]
    models={}
    for s in SEEDS:
        for kind in ("linear","mlp"):
            m=fit(trainrows,kind,s)
            options=[(score(valrows,m,t),t) for t in (.3,.4,.5,.6,.7)]
            best,t=max(options,key=lambda z:(z[0]["correct"],-z[0]["false_negative"],-abs(z[1]-.5)))
            models[f"{kind}_{s}"]={"model":m,"threshold":t,"validation":best}
    ms=dump("weights.json",models);ds=dump("heldout_geometry.json",{"other":[geometry(g) for g in te],"raw7":[geometry(g) for g in target]})
    dump("train_geometry.json",{"train":[geometry(g) for g in tr],"validation":[geometry(g) for g in va]})
    f={"run":os.getenv("GITHUB_RUN_ID"),"parent34":PARENT,"retention":ret,"split":split|{"train_geometries":len(tr),"validation_geometries":len(va),"other_test_geometries":len(te),"raw7_test_geometries":len(target),"train_cases":len(trainrows),"validation_cases":len(valrows)},"weights_sha256":ms,"heldout_geometry_sha256":ds,"organ_contracts_sha256":sha((OUT/"organ_contracts.json").read_bytes()),"models":{k:{"validation":v["validation"],"threshold":v["threshold"],"after_sha":v["model"]["after_sha"],"steps":v["model"]["steps"]} for k,v in models.items()},"authority_delta":0}
    dump("freeze.json",f);print(json.dumps(f,sort_keys=True))
    print("ORGAN_CONTRACT_SUMMARY",json.dumps({k:v for k,v in organs.items() if k in ("workflow_observations","canonical_members","scope","genesis_contract","transport_ack")},sort_keys=True))
def exam():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID")
    models,_=read("frozen","weights.json",f["weights_sha256"]);groups,_=read("frozen","heldout_geometry.json",f["heldout_geometry_sha256"])
    organs,_=read("frozen","organ_contracts.json",f["organ_contracts_sha256"])
    mods=old.native("frozen/native");e=mods[1];results={};certs={}
    for name,gs in groups.items():
        cases=[]
        for g in gs:
            gg=decode(g);assert e.c4free(gg)
            if name=="raw7":assert e.raw_family(gg)==e.RAW7 and e.preserves_target6(gg)
            cases.extend(row(e,gg,m) for m in range(32))
        results[name]={"necessary":score(cases),"majority_zero":{"accuracy":sum(not q["y"] for q in cases)/len(cases)}}
        for k,v in models.items():
            assert sha(old.canon([v["model"]["w"],v["model"]["h"],v["model"]["o"]]))==v["model"]["after_sha"]
            results[name][k]=score(cases,v["model"],v["threshold"])
        # Proof-carrying fast path: necessary impossibility or explicit disjoint cover.
        # Remaining queries need original exact feasibility. No learned guess promoted.
        impossible=sum(not q["necessary"] for q in cases);witness=sum(q["witness"] is not None for q in cases)
        assert all(not q["y"] for q in cases if not q["necessary"]) and all(q["y"] for q in cases if q["witness"] is not None)
        certs[name]={"cases":len(cases),"proved_impossible":impossible,"constructive_witness":witness,"requires_exact_fallback":len(cases)-impossible-witness,"verified_exact_agreement":len(cases)}
        dump(f"cases_{name}.json",cases)
    report={"status":"FUNDAMENTAL_KNOWLEDGE_PLASTICITY__SCIENTIFIC_HOLD","freeze_sha256":h,"retention":f["retention"],"split":f["split"],"results":results,"certificates":certs,"organ_contracts_sha256":f["organ_contracts_sha256"],"organ_transport_ack":False,"promoted":False,"GS_delta_awarded":0,"limitations":["generated neighboring E94 geometries and finite masks; raw-family disjoint split, correlated geometries from same start","RAW7 target star seven states, not full 64 component","supervised structural features, no new mathematical theorem or universal generalization","symbolic fast path, not neural proof; exact oracle computes all exam labels","extra training cost not matched, no measured runtime acceleration","native I0 receipt adapter, AGAPE Guardian, Demiurge BELL and Genesis contract executed in AGAPE runner; no live payload delivery or independent review","I0 historical negative evidence, not live measurement; source links and workflow observations do not establish liveness","no shared backbone or original EGO/SNAP admission"]}
    dump("result.json",report);print(json.dumps(report,sort_keys=True))
if __name__=="__main__":{"train":train,"test":exam}[sys.argv[1]]()
