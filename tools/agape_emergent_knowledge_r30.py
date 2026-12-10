"""R3.0: infer a relation from labeled support, without relation/type/family inputs.
Controlled native-predicate fixtures; not autonomous semantic discovery in production.
"""
import functools,hashlib,itertools,json,math,os,random,sys,time
from pathlib import Path
OUT=Path("r30-evidence")
PARENT="c5ba411c55c3709aab37081aa5dab3a148cd205413064c23c592697eb0a613a2"
SEEDS=(571,613,659)
FAMILIES=("topa","fundamentum","graph_chain","graph_parallel","constant")
COST=.04
POINTS=list(itertools.product((0,1),repeat=4))
MODES=("additive","pair","rubik")
REG=(0.,.002,.01,.03)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def dump(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):
    ps=list(Path(root).rglob(name));assert len(ps)==1,(root,name,ps)
    b=ps[0].read_bytes()
    if pin:assert sha(b)==pin,("HASH_MISMATCH",name)
    return json.loads(b),sha(b)
def native(root):
    sys.path.insert(0,str(Path(root).resolve()))
    import topa
    import r5_e94_six_state_preserving_switch_cube as e94
    import graph_query
    return topa,e94,graph_query
def episode(family,seed):
    rng=random.Random(seed);perm=rng.sample(range(4),4);flips=[rng.randrange(2) for _ in range(4)]
    ids=rng.sample(range(1,1000000),10);n=[str(x) for x in ids]
    def oracle(v,mods):
        a,b,c,d=[v[perm[i]]^flips[i] for i in range(4)]
        topa,e94,g=mods
        if family=="topa":
            left=[ids[0] if a else -ids[0],ids[1],-ids[2]]
            right=[ids[0] if b else -ids[0],ids[3],-ids[4]]
            return int(topa.disjoint(left,right))
        if family=="fundamentum":
            left=frozenset((ids[0],ids[1] if a else ids[2],ids[3]))
            right=frozenset((ids[0],ids[1] if b else ids[4],ids[5]))
            return int(not e94.c4free((left,right)))
        if family in ("graph_chain","graph_parallel"):
            possible=[(0,1),(1,2),(2,3)] if family=="graph_chain" else [(0,1),(1,3),(0,2),(2,3)]
            edges=[{"source":n[i],"target":n[j]} for bit,(i,j) in zip((a,b,c,d),possible) if bit]
            edges.append({"source":n[8],"target":n[9]})
            return int(g.shortest_path({"nodes":[{"id":v} for v in n],"edges":edges},n[0],n[3],max_edges=3)["found"])
        if family=="constant":
            return int(topa.disjoint((ids[0],),(-ids[0],)))
        raise ValueError(family)
    pts=POINTS[:];rng.shuffle(pts)
    active=perm[:{"topa":2,"fundamentum":2,"graph_chain":3,"graph_parallel":4,"constant":0}[family]]
    return pts[:12],pts[12:],oracle,active
def basis(mode):
    maxdegree={"additive":1,"pair":2,"rubik":4}[mode]
    return [()] + [s for k in range(1,maxdegree+1) for s in itertools.combinations(range(4),k)]
def features(v,terms):
    return [math.prod(2*v[i]-1 for i in s) for s in terms]
def sig(x):return 1/(1+math.exp(-max(-40.,min(40.,x))))
def fit(support,mode,reg,seed):
    terms=basis(mode);rng=random.Random(seed)
    w=[rng.uniform(-.01,.01) for _ in terms];before=w[:]
    rows=[(features(v,terms),y) for v,y in support];start=time.perf_counter()
    for _ in range(320):
        g=[0.]*len(w)
        for x,y in rows:
            e=sig(sum(a*b for a,b in zip(w,x)))-y
            for j,z in enumerate(x):g[j]+=e*z
        for j in range(len(w)):
            z=w[j]-.6*g[j]/len(rows)
            w[j]=math.copysign(max(0.,abs(z)-.6*reg),z) if j else z
    assert w!=before
    return {"mode":mode,"terms":terms,"weights":w,"before_sha":sha(canon(before)),"after_sha":sha(canon(w)),"steps":320,"seconds":time.perf_counter()-start}
def probabilities(model):
    return {v:sig(sum(a*b for a,b in zip(model["weights"],features(v,model["terms"])))) for v in POINTS}
def planner(probs):
    @functools.lru_cache(None)
    def solve(obs):
        matching=[v for v in POINTS if all(a is None or a==b for a,b in zip(obs,v))]
        p=sum(probs[v] for v in matching)/len(matching)
        best=(max(p,1-p),None,int(p>=.5))
        for i,x in enumerate(obs):
            if x is not None:continue
            branches=[]
            for b in (0,1):
                nxt=list(obs);nxt[i]=b;branches.append(solve(tuple(nxt))[0])
            val=sum(branches)/2-COST
            if val>best[0]+1e-10:best=(val,i,None)
        return best
    return solve
def predict(model,query):
    p=probabilities(model);solve=planner(p);out=[]
    for v in query:
        obs=[None]*4;asked=[]
        for _ in range(5):
            _,i,y=solve(tuple(obs))
            if i is None:break
            assert i not in asked;asked.append(i);obs[i]=v[i]
        else:raise AssertionError("QUERY_LIMIT")
        out.append({"v":v,"full":int(p[v]>=.5),"probability":p[v],"adaptive":y,"asked":asked})
    return out
def score(pred,ys):
    n=len(ys);full=sum(p["full"]==y for p,y in zip(pred,ys));adaptive=sum(p["adaptive"]==y for p,y in zip(pred,ys))
    q=sum(len(p["asked"]) for p in pred)
    return {"n":n,"full_correct":full,"adaptive_correct":adaptive,"queries":q,"full_utility":full/n-4*COST,"adaptive_utility":(adaptive-COST*q)/n,"brier":sum((p["probability"]-y)**2 for p,y in zip(pred,ys))/n}
def discover(model):
    # Coefficient mass identifies useful sources; no family, truth mask, or type enters fit.
    importance=[sum(abs(w) for term,w in zip(model["terms"],model["weights"]) if i in term) for i in range(4)]
    mx=max(importance)
    return [i for i,x in enumerate(importance) if mx>.05 and x>=.25*mx],importance
def retention():
    import agape_combinatorial_value_r29 as old
    p,h=read("parent29","freeze.json",PARENT)
    prior,_=read("parent29","prior.json",p["prior_sha"])
    rep,_=read("history29","result.json");assert rep["freeze_sha256"]==h
    count=0;weights={}
    for a in p["forecasts"]:
        s=a["seed"]
        for name,v in a["arms"].items():
            w,hh=read("parent29",f"{name}_after_{s}.json",v["after"]);weights[f"{name}_{s}"]=hh
            for f in p["test_families"]:
                for ts in p["test_seeds"]:
                    rr,_=read("history29",f"cases_{f}_{ts}.json")
                    ref=next(x for x in rep["results"] if x["seed"]==s and x["family"]==f and x["test_seed"]==ts)["arms"][name]
                    got=old.score(rr,w,name=="rubik",prior)
                    assert abs(got["brier_full"]-ref["brier_full"])<1e-12
                    for m,vv in got["policies"].items():
                        for k in ("correct","queries","net_utility"):assert abs(vv[k]-ref["policies"][m][k])<1e-12
                    count+=1
    return {"status":"R29_FROZEN_REPLAY_PASS","comparisons":count,"weights":weights,"backbone_transfer":False}
def calibrate():
    mods=native("native");ret=retention()
    results=[]
    # Hyperparameter selection uses only development tasks of two original predicate families.
    for mode in MODES:
        for reg in REG:
            metrics=[]
            for fi,f in enumerate(FAMILIES[:2]):
                for i in range(8):
                    seed=83000+fi*100+i
                    sp,qp,oracle,_=episode(f,seed)
                    support=[(v,oracle(v,mods)) for v in sp]
                    model=fit(support,mode,reg,seed)
                    pp=predict(model,qp)
                    ys=[oracle(v,mods) for v in qp]
                    metrics.append(score(pp,ys))
            results.append({"mode":mode,"reg":reg,"mean_utility":sum(x["adaptive_utility"] for x in metrics)/len(metrics),"mean_brier":sum(x["brier"] for x in metrics)/len(metrics)})
    selected={m:min((x for x in results if x["mode"]==m),key=lambda x:(-x["mean_utility"],x["mean_brier"],x["reg"]))["reg"] for m in MODES}
    f={"run":os.getenv("GITHUB_RUN_ID"),"parent29":PARENT,"retention":ret,"calibration":results,"selected":selected,"test_seeds":SEEDS,"test_families":FAMILIES,"episodes_per_family_seed":8,"support_labels_per_episode":12,"test_points_per_episode":4,"query_cost_proxy":COST,"independent_witness":False,"input_contract":"only four binary source values and 12 labeled support examples; no family, relation, active slots or rule truth in fit/predict"}
    dump("freeze.json",f);print(json.dumps(f,sort_keys=True))
def test():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID") and tuple(f["test_seeds"])==SEEDS
    mods=native("frozen/native")
    results=[];forecasts=[]
    for s in SEEDS:
        for fi,family in enumerate(FAMILIES):
            for i in range(8):
                seed=s*10000+fi*100+i
                sp,qp,oracle,active=episode(family,seed)
                support=[(v,oracle(v,mods)) for v in sp]
                models={m:fit(support,m,f["selected"][m],seed) for m in MODES}
                preds={m:predict(model,qp) for m,model in models.items()}
                # Freeze all predictions BEFORE evaluating any query labels, within the same runner.
                receipt={"seed":seed,"support":support,"query":qp,"models":models,"predictions":preds}
                rh=dump(f"forecast_{seed}.json",receipt);forecasts.append(rh)
                ys=[oracle(v,mods) for v in qp]
                metrics={}
                for m,model in models.items():
                    selected,importance=discover(model)
                    metrics[m]=score(preds[m],ys)|{"selected_sources":selected,"source_importance":importance,"exact_source_set":set(selected)==set(active)}
                majority=int(sum(y for _,y in support)>=len(support)/2)
                results.append({"seed":s,"episode":seed,"family":family,"active_sources":active,"truth":ys,"forecast_sha256":rh,"metrics":metrics,"majority_correct":sum(y==majority for y in ys)})
    summary={}
    for family in FAMILIES:
        rows=[r for r in results if r["family"]==family];n=sum(r["metrics"]["rubik"]["n"] for r in rows)
        summary[family]={m:{"episodes":len(rows),"test_n":n,"full_accuracy":sum(r["metrics"][m]["full_correct"] for r in rows)/n,"adaptive_accuracy":sum(r["metrics"][m]["adaptive_correct"] for r in rows)/n,"queries_per_case":sum(r["metrics"][m]["queries"] for r in rows)/n,"adaptive_utility":sum(r["metrics"][m]["adaptive_utility"] for r in rows)/len(rows),"mean_brier":sum(r["metrics"][m]["brier"] for r in rows)/len(rows),"exact_source_sets":sum(r["metrics"][m]["exact_source_set"] for r in rows)} for m in MODES}
        summary[family]["majority_accuracy"]=sum(r["majority_correct"] for r in rows)/n
    report={"status":"SUPPORT_CONDITIONED_RELATION_DISCOVERY__SCIENTIFIC_HOLD","freeze_sha256":h,"retention":f["retention"],"results":results,"summary":summary,"episodes":len(results),"unique_test_points":4*len(results),"forecast_count":len(forecasts),"trained_heads":3*len(results),"promoted":False,"GS_delta_awarded":0,"limitations":["synthetic fixtures evaluated by original predicates; not production knowledge or semantic parsing","12 labeled support observations per task; not zero-shot discovery","four binary inputs; polynomial interaction basis supplied, not invented by model","meta hyperparameter selection on two development families; graph chain/parallel withheld","source selection uses fixed coefficient-mass threshold; no independent witness","per-task trained logistic heads, no shared neural backbone or live organs","adaptive masked observation with cost proxy, not real acquisition","no independent EGO/SNAP or AIFC; no promotion"]}
    dump("result.json",report);print(json.dumps({k:v for k,v in report.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":calibrate,"test":test}[sys.argv[1]]()
