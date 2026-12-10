"""AGAPE R2.9: measured combinatorial inference on original proof/query functions.
Fixtures are generated, not production data. Original TOPA, E94 and graph query
compute labels. No live organ federation or independent scientific admission.
"""
import hashlib,itertools,json,math,os,random,sys,time
from pathlib import Path
OUT=Path("r29-evidence")
SEEDS=(11,23,37);TEST=(419,461,503)
PARENT="ab085c6f3bd1c24d9318fe08990873d5352206dda577571cae0d9401ad0da753"
COST=.04
FAMILIES={"topa":"opposition","fundamentum":"joint","graph":"joint"}
def sha(b):return hashlib.sha256(b).hexdigest()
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
def cases(family,seed,groups,mods):
    topa,e94,graph=mods
    rng=random.Random(seed)
    out=[]
    for g in range(groups):
        ids=rng.sample(range(1,1000000),9)
        for a,b in itertools.product((0,1),repeat=2):
            if family=="topa":
                left=[ids[0] if a else -ids[0],ids[1],-ids[2]]
                right=[ids[0] if b else -ids[0],ids[3],-ids[4]]
                fixture={"left":left,"right":right}
                y=int(topa.disjoint(left,right))
            elif family=="fundamentum":
                left=frozenset((ids[0],ids[1] if a else ids[2],ids[3]))
                right=frozenset((ids[0],ids[1] if b else ids[4],ids[5]))
                fixture={"left":sorted(left),"right":sorted(right)}
                y=int(not e94.c4free((left,right)))
            elif family=="graph":
                n=[str(v) for v in ids]
                edges=[{"source":n[3],"target":n[4]},{"source":n[5],"target":n[0]}]
                if a:edges.append({"source":n[0],"target":n[1]})
                if b:edges.append({"source":n[1],"target":n[2]})
                rng.shuffle(edges)
                fixture={"nodes":[{"id":v} for v in n],"edges":edges}
                y=int(graph.shortest_path(fixture,n[0],n[2],max_edges=2)["found"])
            else:raise ValueError(family)
            ident=sha(json.dumps([family,seed,g,a,b,fixture],sort_keys=True).encode())
            out.append({"id":ident,"family":family,"relation":FAMILIES[family],"v":[a,b],"y":y,"fixture":fixture})
    rng.shuffle(out)
    assert len({q["id"] for q in out})==len(out)
    return out
def obs(q,m):
    return tuple(q["v"][i] if m&(1<<i) else None for i in range(2))
def features(relation,v,m,inter):
    a,b=[float(2*v[i]-1) if m&(1<<i) else 0. for i in range(2)]
    ma,mb=[float(bool(m&(1<<i))) for i in range(2)]
    z=[1.,ma,mb,a,b]
    if inter:z.append(a*b)
    # The task relation is declared, not the correct result or hidden observations.
    return z+[0.]*len(z) if relation=="opposition" else [0.]*len(z)+z
def sig(z):return 1/(1+math.exp(-max(-40.,min(40.,z))))
def pred(w,rel,v,m,inter):
    return sig(sum(a*b for a,b in zip(w,features(rel,v,m,inter))))
def train_head(rr,seed,inter):
    rng=random.Random(seed);d=len(features("joint",(0,0),3,inter))
    w=[rng.uniform(-.1,.1) for _ in range(d)];before=w[:]
    # Same exact weighted examples and optimizer steps for both arms.
    from collections import Counter
    cnt=Counter((tuple(features(q["relation"],obs(q,m),m,inter)),q["y"]) for q in rr for m in range(4))
    n=sum(cnt.values());start=time.perf_counter()
    for _ in range(600):
        g=[0.]*d
        for (x,y),k in cnt.items():
            e=(sig(sum(a*b for a,b in zip(w,x)))-y)*k
            for j in range(d):g[j]+=e*x[j]
        for j in range(d):w[j]-=1.0*(g[j]/n+.00001*w[j])
    assert before!=w
    return before,w,{"steps":600,"parameters":d,"weighted_examples":n*600,"unique_patterns":len(cnt),"seconds":time.perf_counter()-start}
def choice(w,rel,v,m,inter,prior):
    p=pred(w,rel,v,m,inter)
    best=(max(p,1-p),None,int(p>=.5))
    matches=[x for x in prior[rel] if all(not m&(1<<i) or x[i]==v[i] for i in range(2))]
    if not matches:return best
    for i in range(2):
        if m&(1<<i):continue
        value=-COST
        for b in (0,1):
            prob=sum(x[i]==b for x in matches)/len(matches)
            if prob:
                q=list(v);q[i]=b
                value+=prob*choice(w,rel,tuple(q),m|(1<<i),inter,prior)[0]
        if value>best[0]+1e-10:best=(value,i,None)
    return best
def evaluate(rr,w,inter,prior,mode):
    out=[];start=time.perf_counter()
    for q in rr:
        m={"none":0,"A":1,"B":2,"AB":3,"adaptive":0,"symbolic":3,"constant":0}[mode]
        if mode=="adaptive":
            for _ in range(3):
                _,i,y=choice(w,q["relation"],obs(q,m),m,inter,prior)
                if i is None:break
                assert not m&(1<<i);m|=1<<i
            else:raise AssertionError("QUERY_BUDGET")
        elif mode=="symbolic":
            # Explicit rule baseline, not a learned model or ground-truth lookup.
            a,b=q["v"];y=int(a!=b) if q["relation"]=="opposition" else int(bool(a and b))
        elif mode=="constant":y=0
        else:y=int(pred(w,q["relation"],obs(q,m),m,inter)>=.5)
        n=m.bit_count();assert n<=2
        ok=int(y==q["y"])
        out.append({"id":q["id"],"mask":m,"prediction":y,"correct":ok,"queries":n,"utility":ok-COST*n})
    n=len(out)
    return {"n":n,"correct":sum(x["correct"] for x in out),"accuracy":sum(x["correct"] for x in out)/n,"queries":sum(x["queries"] for x in out),"net_utility":sum(x["utility"] for x in out)/n,"seconds":time.perf_counter()-start,"decisions":out}
MODES=("none","A","B","AB","adaptive","symbolic","constant")
def score(rr,w,inter,prior):
    d={m:evaluate(rr,w,inter,prior,m) for m in MODES}
    u={k:v["net_utility"] for k,v in d.items()}
    return {"policies":d,"factorial_interaction":u["AB"]-u["A"]-u["B"]+u["none"],"brier_full":sum((pred(w,q["relation"],obs(q,3),3,inter)-q["y"])**2 for q in rr)/len(rr)}
def retention():
    import agape_rubik_value_r28 as old
    p,h=read("parent28","freeze.json",PARENT)
    rr,_=read("parent28","train_rows.json",p["train_sha"])
    report,_=read("history28","result.json")
    assert report["freeze_sha256"]==h
    counts=0;hashes={}
    for a in p["forecasts"]:
        s=a["seed"]
        for name,v in a["arms"].items():
            w,h=read("parent28",f"{name}_after_{s}.json",v["after"])
            hashes[f"{name}_{s}"]=h
            for ts in (311,359,401):
                rep,_=read("history28",f"original_{ts}.json")
                ref=next(x for x in report["results"] if x["seed"]==s and x["test_seed"]==ts)["arms"][name]
                got=old.metrics(old.rows(rep),rr,w,name=="rubik")
                assert abs(got["brier"]-ref["brier"])<1e-12
                for mode,metric in got["policies"].items():
                    prev=ref["policies"][mode]
                    for k in ("success","queries","interventions","retention_losses","net_utility"):
                        assert abs(metric[k]-prev[k])<1e-12,(s,name,ts,mode,k)
                counts+=1
    return {"status":"FROZEN_PARENT_REPLAY_PASS","comparisons":counts,"weights":hashes,"backbone_transfer":False}
def train():
    mods=native("native")
    ret=retention()
    tr=cases("topa",71001,40,mods)+cases("fundamentum",71002,40,mods)
    va={f:cases(f,72001+i,16,mods) for i,f in enumerate(("topa","fundamentum"))}
    prior={rel:[list(q["v"]) for q in tr if q["relation"]==rel] for rel in ("opposition","joint")}
    dump("train_cases.json",tr);dump("validation_cases.json",va);prior_sha=dump("prior.json",prior)
    forecasts=[]
    for s in SEEDS:
        arms={}
        for name,inter in (("additive",False),("rubik",True)):
            before,w,info=train_head(tr,s,inter);b=dump(f"{name}_before_{s}.json",before);a=dump(f"{name}_after_{s}.json",w);assert b!=a
            arms[name]={"before":b,"after":a,"training":info,"validation":{f:score(q,w,inter,prior) for f,q in va.items()}}
        forecasts.append({"seed":s,"arms":arms})
    f={"schema":"janus.agape.r29.freeze.v1","run":os.getenv("GITHUB_RUN_ID"),"parent28":PARENT,"retention":ret,"train_cases":len(tr),"validation_cases":sum(map(len,va.values())),"train_sha":sha((OUT/"train_cases.json").read_bytes()),"prior_sha":prior_sha,"test_seeds":TEST,"test_families":list(FAMILIES),"heldout_family":"graph","forecasts":forecasts,"query_cost_proxy":COST,"independent_witness":False}
    dump("freeze.json",f);print(json.dumps({k:v for k,v in f.items() if k!="forecasts"},sort_keys=True))
def test():
    f,h=read("frozen","freeze.json")
    assert f["run"]==os.getenv("GITHUB_RUN_ID") and tuple(f["test_seeds"])==TEST
    prior,_=read("frozen","prior.json",f["prior_sha"]);tr,_=read("frozen","train_cases.json",f["train_sha"])
    mods=native("frozen/native")
    tests={}
    for i,family in enumerate(FAMILIES):
        for s in TEST:
            qs=cases(family,1000*s+i,24,mods)
            assert not {q["id"] for q in qs}&{q["id"] for q in tr}
            tests[family,s]=qs;dump(f"cases_{family}_{s}.json",qs)
    result=[]
    for a in f["forecasts"]:
        s=a["seed"];w={k:read("frozen",f"{k}_after_{s}.json",v["after"])[0] for k,v in a["arms"].items()}
        for (family,ts),qs in tests.items():
            arms={k:score(qs,v,k=="rubik",prior) for k,v in w.items()}
            row={"seed":s,"family":family,"test_seed":ts,"arms":arms};result.append(row)
            print(json.dumps({"seed":s,"family":family,"test_seed":ts,"arms":{k:{"brier_full":v["brier_full"],"interaction":v["factorial_interaction"],"policies":{n:{a:b for a,b in m.items() if a!="decisions"} for n,m in v["policies"].items()}} for k,v in arms.items()}},sort_keys=True))
    topa=[r for r in result if r["family"]=="topa"];graph=[r for r in result if r["family"]=="graph"]
    def u(r,arm,mode):return r["arms"][arm]["policies"][mode]["net_utility"]
    report={"status":"COMBINATORIAL_FIXTURE_EXAM__SCIENTIFIC_HOLD","freeze_sha256":h,"unique_test_cases":sum(map(len,tests.values())),"retention":f["retention"],"results":result,"positive_topa_interaction_all":all(r["arms"]["rubik"]["factorial_interaction"]>1e-9 for r in topa),"beats_additive_topa_all":all(u(r,"rubik","AB")>u(r,"additive","AB")+1e-9 for r in topa),"graph_full_accuracy_all":all(r["arms"]["rubik"]["policies"]["AB"]["accuracy"]==1. for r in graph),"adaptive_beats_additive_all":all(u(r,"rubik","adaptive")>=u(r,"additive","adaptive")-1e-9 for r in result),"promoted":False,"GS_delta_awarded":0,"limitations":["generated fixtures, native predicates compute labels","two binary extracted views, hand-designed relation contract; no raw knowledge parsing","held-out graph uses same joint relation as E94, not novel relation discovery","interaction logistic head vs additive; parameter counts differ","symbolic rule is strong baseline, not learned","fixed query cost proxy, not real acquisition; no live BEETLE/SIMPTOMAT/TACHYON/AUTODIDACT","frozen parent replay preserves past behavior but no shared backbone transfer","separate runner not independent EGO/SNAP or AIFC"]}
    dump("result.json",report);print(json.dumps({k:v for k,v in report.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":train,"test":test}[sys.argv[1]]()
