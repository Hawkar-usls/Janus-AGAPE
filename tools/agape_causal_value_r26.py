"""R2.6: protected learning from measured paired intervention receipts.
Offline policy replay over fresh executions of the original reviewed MonkeyPatcher.
Not production dispatch, not AIFC independent-future evidence, not native AUTODIDACT.
"""
import hashlib,json,math,random,sys,time,os
from pathlib import Path
OUT=Path("r26-evidence")
PINS={41:"e511b3a8886de3381e3df2a023f0423e54b0cca82f1760cc0ae6e6e59eedfcfe",83:"9c22dc3eca1add2a4672a48fce6a9b015f059321e2e99c1396673c280e2b856d"}
PARENT={11:"379f56a2bcd01fa47de009cbd21769c13533be4a6ea138d8b01a5823ce3d2e51",23:"713ddbedbce705fb18c5829caa44512549080481c044803cab737fcfd705866a",37:"21d426132568b08730635cab23072dab0a3872fda1ec04406dedf2de1fc630ed"}
SEEDS=(11,23,37)
EXAM=(113,157,199)
COST=.10
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(path.read_bytes())
def read(root,name,pin=None):
    ps=list(Path(root).rglob(name));assert len(ps)==1,(root,name,ps)
    b=ps[0].read_bytes()
    if pin:assert sha(b)==pin,("SOURCE_HASH_MISMATCH",name)
    return json.loads(b)
def bus_rows(report):
    assert report["rollback_exact"] and report["retention_losses"]==0
    return [{"feature":float(q["kind"]=="late"),"base":int(q["baseline_pass"]),"treated":int(q["patched_pass"])} for q in report["cases"]]
def transfer_rows(report):
    t=report["r2_4_causal_transfer"];assert t["rollback_exact"] and t["retention_losses"]==0
    return [{"feature":float(q["append"]),"base":int(q["baseline"]["correct"]),"treated":int(q["patched"]["correct"])} for q in t["cases"]]
def init(seed):
    r=random.Random(seed)
    return {"w":[[r.uniform(-.2,.2),r.uniform(-.2,.2)] for _ in range(4)],"o":[r.uniform(-.2,.2) for _ in range(5)]}
def forward(m,x):
    h=[math.tanh(w[0]*x+w[1]) for w in m["w"]]+[1.]
    return h,math.tanh(sum(a*b for a,b in zip(m["o"],h)))
def update(m,x,y):
    h,p=forward(m,x);e=(p-y)*(1-p*p)
    g=[e*m["o"][j]*(1-h[j]*h[j]) for j in range(4)]
    for j in range(5):m["o"][j]-=.04*e*h[j]
    for j in range(4):
        m["w"][j][0]-=.04*g[j]*x;m["w"][j][1]-=.04*g[j]
def policy(rows,pred,mode,seed=0):
    # Bounded advisory only; both potential outcomes measured on isolated original code.
    # Equal max query budget: at most one reviewed intervention per case.
    rng=random.Random(seed);order=list(range(len(rows)));rng.shuffle(order)
    count=sum(pred[q["feature"]]>COST for q in rows)
    chosen=set(order[:count]);out=[]
    for i,q in enumerate(rows):
        x=q["feature"];p=pred[x]
        take={"none":False,"always":True,"random_matched":i in chosen,"neural":p>COST,"rule":bool(x)}[mode]
        y=q["treated"] if take else q["base"]
        out.append({"case":i,"feature":x,"selected":take,"success":y,"benefit":q["treated"]-q["base"],"net":y-COST*take,"loss":int(take and q["base"]>q["treated"])})
    return {"n":len(rows),"success":sum(q["success"] for q in out),"queries":sum(q["selected"] for q in out),"retention_losses":sum(q["loss"] for q in out),"net_utility":sum(q["net"] for q in out)/len(rows),"decisions":out}
def train():
    OUT.mkdir(exist_ok=True)
    p={seed:sha(json.dumps(read("parent25",f"after_{seed}.json",PARENT[seed]),sort_keys=True).encode()) for seed in SEEDS}
    tr=bus_rows(read("history","seed41.json",PINS[41]));va=bus_rows(read("history","seed83.json",PINS[83]))
    assert {q["feature"] for q in tr}=={0.,1.}
    forecasts=[]
    for seed in SEEDS:
        m=init(seed);before=dump(OUT/f"before_{seed}.json",m)
        rng=random.Random(seed);start=time.perf_counter()
        for _ in range(120):
            ix=list(range(len(tr)));rng.shuffle(ix)
            for i in ix:
                q=tr[i];update(m,q["feature"],q["treated"]-q["base"])
        after=dump(OUT/f"after_{seed}.json",m);assert before!=after
        pred={x:forward(m,x)[1] for x in (0.,1.)}
        forecasts.append({"seed":seed,"before":before,"after":after,"updates":120*len(tr),"seconds":time.perf_counter()-start,"prediction":[pred[0.],pred[1.]],"validation":{k:policy(va,pred,k,seed) for k in ("none","always","random_matched","rule","neural")}})
    dump(OUT/"freeze.json",{"schema":"janus.agape.r26.freeze.v1","run":os.getenv("GITHUB_RUN_ID"),"source_report_pins":PINS,"parent25_pins":PARENT,"parent25_unchanged":p,"train_family":"EventBus","validation_family":"EventBus","test_family":"ModuleIntegrator","test_seeds":EXAM,"intervention_cost_proxy":COST,"forecasts":forecasts,"independent_witness":False})
def test():
    frozen=read("frozen","freeze.json");assert tuple(frozen["test_seeds"])==EXAM and frozen["run"]==os.getenv("GITHUB_RUN_ID")
    # The test job begins only after the train artifact was uploaded.
    sys.path.insert(0,str(Path("original/tools").resolve()))
    import monkey_patcher_r2_exam as original
    tests=[]
    for seed in EXAM:
        t=time.perf_counter();rep=original.exam(seed)
        dump(OUT/f"original_{seed}.json",rep)
        tests.append((seed,transfer_rows(rep),time.perf_counter()-t))
    results=[]
    for f in frozen["forecasts"]:
        seed=f["seed"];m=read("frozen",f"after_{seed}.json",f["after"])
        pred={x:forward(m,x)[1] for x in (0.,1.)}
        assert list(pred.values())==f["prediction"]
        rows=[]
        for test_seed,qs,t in tests:
            realized=[sum(q["treated"]-q["base"] for q in qs if q["feature"]==x)/sum(q["feature"]==x for q in qs) for x in (0.,1.)]
            comparisons={k:policy(qs,pred,k,seed+test_seed) for k in ("none","always","random_matched","rule","neural")}
            rows.append({"test_seed":test_seed,"original_exam_seconds":t,"realized_effect":realized,"forecast_mae":sum(abs(a-b) for a,b in zip(f["prediction"],realized))/2,"comparisons":comparisons})
        results.append({"seed":seed,"weights_sha256":f["after"],"tests":rows})
    qualified=all(t["comparisons"]["neural"]["net_utility"]>t["comparisons"]["none"]["net_utility"] and t["comparisons"]["neural"]["net_utility"]>=t["comparisons"]["rule"]["net_utility"] and not t["comparisons"]["neural"]["retention_losses"] for r in results for t in r["tests"])
    # Keep all decisions including negative evidence. No production admission.
    report={"status":"PAIRED_POLICY_REPLAY__SCIENTIFIC_HOLD","run":os.getenv("GITHUB_RUN_ID"),"freeze_sha256":sha(next(Path("frozen").rglob("freeze.json")).read_bytes()),"results":results,"qualified":qualified,"promoted":False,"GS_delta_awarded":0,"limitations":["controlled fixtures on original code, not production tasks","causal effect of reviewed patch, not causal effect of knowledge itself","offline policy replay; the model does not dispatch interventions","single binary precondition known before intervention; rule baseline is strong","fixed abstract cost, not measured API credits or equal CPU cost","AIFC-inspired freeze only; no external witness or independent SNAP/EGO","R2.5 parent checkpoints verified but this is a separate causal head; no backbone transfer","no live BEETLE/SIMPTOMAT/TACHYON/AUTODIDACT/SAMURAI integration"]}
    dump(OUT/"result.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
    for r in results:
        for t in r["tests"]:
            print(json.dumps({"seed":r["seed"],"test_seed":t["test_seed"],"forecast_mae":t["forecast_mae"],"metrics":{k:{a:b for a,b in v.items() if a!="decisions"} for k,v in t["comparisons"].items()}}))
if __name__=="__main__":
    {"train":train,"test":test}[sys.argv[1]]()
