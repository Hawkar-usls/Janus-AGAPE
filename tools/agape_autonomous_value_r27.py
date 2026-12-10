"""R2.7 bounded information-acquisition pilot on observed original-code traces.
RUBIK-inspired reversible view registration. Not native Retina execution, clinical
diagnosis, live search, or independent AIFC evidence. All production authority zero.
"""
import collections,hashlib,json,math,os,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path("native").resolve()))
OUT=Path("r27-evidence")
SEEDS=(11,23,37); EXAM=(223,269,307)
PATCH=.10; QUERY=.02
PARENT="a6760f1b689aebbeb0707522c02a237d47422afe713eafc117eb81d5be24ba60"
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):
    ps=list(Path(root).rglob(name));assert len(ps)==1,(name,ps)
    raw=ps[0].read_bytes()
    if pin:assert sha(raw)==pin
    return json.loads(raw),sha(raw)
def rows(rep):
    t=rep["r2_4_causal_transfer"];assert t["rollback_exact"] and not t["retention_losses"]
    out=[]
    for i,q in enumerate(t["cases"]):
        b=q["baseline"]
        # No append/fault flag, corrected trace, or correctness label enters input.
        # Coarse observed failure counter is available; detailed trace costs a query.
        v=(float(b["fault_count"])/2.,float(len(b["errors"])),min(1.,len(b["trace"])/6.))
        rotated=(v[2],v[0],v[1]);restored=(rotated[1],rotated[2],rotated[0])
        assert restored==v
        out.append({"id":i,"view":v,"base":int(b["correct"]),"treated":int(q["patched"]["correct"])})
    return out
def x(q,full):
    v=q["view"]
    return [v[0],v[1] if full else 0.,v[2] if full else 0.,float(full),1.]
def init(seed):
    r=random.Random(seed)
    return {"w":[[r.uniform(-.2,.2) for _ in range(5)] for _ in range(6)],"o":[[r.uniform(-.2,.2) for _ in range(7)] for _ in range(2)]}
def forward(m,v):
    h=[math.tanh(sum(a*b for a,b in zip(w,v))) for w in m["w"]]+[1.]
    return h,[math.tanh(sum(a*b for a,b in zip(w,h))) for w in m["o"]]
def update(m,v,y):
    h,p=forward(m,v);e=[(p[i]-y[i])*(1-p[i]**2) for i in range(2)]
    g=[(1-h[j]**2)*sum(e[i]*m["o"][i][j] for i in range(2)) for j in range(6)]
    for i in range(2):
        for j in range(7):m["o"][i][j]-=.035*e[i]*h[j]
    for j in range(6):
        for k in range(5):m["w"][j][k]-=.035*g[j]*v[k]
def fit(m,rr,seed):
    groups=collections.defaultdict(list)
    for q in rr:groups[q["view"][0]].append(q["treated"]-q["base"])
    target={}
    for k,a in groups.items():
        mu=sum(a)/len(a)
        target[k]=sum(max(0.,z-PATCH) for z in a)/len(a)-QUERY-max(0.,mu-PATCH)
    samples=[]
    for q in rr:
        gain=q["treated"]-q["base"]
        samples.extend([(x(q,False),[gain,target[q["view"][0]]]),(x(q,True),[gain,0.])])
    rng=random.Random(seed)
    for _ in range(180):
        rng.shuffle(samples)
        for v,y in samples:update(m,v,y)
    return 180*len(samples),{str(k):v for k,v in target.items()}
def evaluate(m,rr,mode,seed):
    t=time.perf_counter()
    queries=success=patches=losses=0;utility=0.;decisions=[]
    pre=[forward(m,x(q,False))[1] for q in rr]
    requested=sum(p[1]>0. for p in pre)
    indices=list(range(len(rr)));random.Random(seed).shuffle(indices)
    chosen=set(indices[:requested])
    for i,q in enumerate(rr):
        p=pre[i]
        query={"none":False,"always_patch":False,"coarse":False,"always_query":True,"random_matched":i in chosen,"neural":p[1]>0.,"error_rule":True}[mode]
        if mode=="none":take=False
        elif mode=="always_patch":take=True
        elif mode=="error_rule":take=q["view"][1]>0.
        else:
            gain=forward(m,x(q,True))[1][0] if query else p[0]
            take=gain>PATCH
        y=q["treated"] if take else q["base"]
        u=y-PATCH*take-QUERY*query
        success+=y;queries+=query;patches+=take;utility+=u;losses+=int(take and q["treated"]<q["base"])
        decisions.append({"case":q["id"],"query":query,"intervention":take,"success":y,"utility":u,"predicted_query_gain":p[1]})
    return {"n":len(rr),"success":success,"queries":queries,"interventions":patches,"retention_losses":losses,"net_utility":utility/len(rr),"seconds":time.perf_counter()-t,"decisions":decisions}
MODES=("none","always_patch","coarse","always_query","random_matched","error_rule","neural")
def contracts():
    import beetle_runtime_consumer as b
    import simptomat_r4 as s
    import tachyon as t
    raw=Path("native/beetle_batch.json").read_bytes();a=json.loads(Path("native/beetle_ack.json").read_text())
    assert sha(raw)==a["sha256"] and a["status"]==b.INBOX_STATUS
    entry={"batch_id":a["batch_id"],"sequence":a["last_sequence"],"sha256":a["sha256"]}
    result=b.triage(json.loads(raw),entry,sha(Path(b.__file__).read_bytes()))
    assert not result["capabilities"]["is_direct_gradient_signal"] and not result["capabilities"]["is_verified_evidence"]
    try:s.features({"synthetic_only":False})
    except ValueError as exc:reason=str(exc)
    else:raise AssertionError("SIMPTOMAT_SCOPE_BYPASS")
    assert t.constraints({"synthetic_only":False,"terminal_kind":"OBSERVED","witness_reports":[]}) is None
    return {"beetle":{"status":result["status"],"triaged":result["items_triaged"],"routes":result["research_routes"],"input_sha256":sha(raw),"training_admitted":False},"simptomat":{"status":"HOLD_REAL_INPUT_UNSUPPORTED","reason":reason},"tachyon":{"status":"HOLD_REAL_BENEFIT_FORECAST_UNSUPPORTED"}}
def train():
    OUT.mkdir(exist_ok=True)
    _,parent_hash=read("parent26","freeze.json",PARENT)
    tr=[];source={}
    for seed in (113,157,199):
        rep,h=read("history",f"original_{seed}.json");source[str(seed)]=h
        assert rep["seed"]==seed
        if seed==199:va=rows(rep)
        else:tr+=rows(rep)
    # Original interfaces exercised but unverified discoveries and incompatible inputs never enter labels.
    gates=contracts();dump("native_contracts.json",gates)
    fs=[]
    for seed in SEEDS:
        m=init(seed);before=dump(f"before_{seed}.json",m);n,target=fit(m,tr,seed);after=dump(f"after_{seed}.json",m);assert before!=after
        val={mode:evaluate(m,va,mode,seed) for mode in MODES}
        fs.append({"seed":seed,"before":before,"after":after,"updates":n,"teacher_query_targets":target,"validation":val})
    dump("freeze.json",{"run":os.getenv("GITHUB_RUN_ID"),"parent26_freeze":parent_hash,"source":source,"train_n":len(tr),"validation_n":len(va),"test_seeds":EXAM,"cost_proxy":{"query":QUERY,"intervention":PATCH},"forecasts":fs,"native_contracts":gates,"independent_witness":False})
def test():
    OUT.mkdir(exist_ok=True)
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID") and tuple(f["test_seeds"])==EXAM
    sys.path.insert(0,str(Path("original/tools").resolve()))
    import monkey_patcher_r2_exam as original
    test_data=[]
    for seed in EXAM:
        rep=original.exam(seed);dump(f"original_{seed}.json",rep);test_data.append((seed,rows(rep)))
    result=[]
    for a in f["forecasts"]:
        m,_=read("frozen",f"after_{a['seed']}.json",a["after"])
        for ts,rr in test_data:
            metrics={k:evaluate(m,rr,k,a["seed"]+ts) for k in MODES}
            n=metrics["neural"]
            result.append({"model_seed":a["seed"],"test_seed":ts,"metrics":metrics,"beats_coarse":n["net_utility"]>metrics["coarse"]["net_utility"],"beats_rule":n["net_utility"]>metrics["error_rule"]["net_utility"],"no_losses":n["retention_losses"]==0})
    report={"status":"CONTROLLED_INFORMATION_ACQUISITION_REPLAY__SCIENTIFIC_HOLD","freeze_sha256":h,"results":result,"beats_coarse_all":all(x["beats_coarse"] for x in result),"beats_rule_all":all(x["beats_rule"] for x in result),"retention_all":all(x["no_losses"] for x in result),"promoted":False,"GS_delta_awarded":0,"limitations":["same target component across train and test seeds, not unseen defect families","observed baseline traces from controlled real-code fixtures, acquisition is a masked replay not live knowledge retrieval","RUBIK-inspired reversible view registration, not original Retina execution","query and intervention costs abstract proxies; runtime recorded separately","BEETLE triage original; no discovery was verified as intervention knowledge","original SIMPTOMAT and TACHYON explicitly remain HOLD; no native AUTODIDACT or independent AIFC/EGO/SNAP","separate candidate head, parent freeze verified not backbone transfer"]}
    dump("result.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
    for r in result:print(json.dumps({"model_seed":r["model_seed"],"test_seed":r["test_seed"],"metrics":{k:{a:b for a,b in v.items() if a!="decisions"} for k,v in r["metrics"].items()}},sort_keys=True))
if __name__=="__main__":{"train":train,"test":test}[sys.argv[1]]()
