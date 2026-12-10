"""AGAPE R2.8: reversible knowledge mask cube, learned interactions and value of information.
Controlled measured trace replay only; no live discovery or native Retina execution.
"""
import hashlib,itertools,json,math,os,random,sys,time
from pathlib import Path
OUT=Path("r28-evidence")
SEEDS=(11,23,37); TEST=(311,359,401)
PATCH=.10; COST=(0.,.01,.01)
PARENT="8cd35143b5e4d011feda5bd6fe916352b5109c623be3980ec1a5e3a42ecfa2cd"
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):
    p=list(Path(root).rglob(name));assert len(p)==1,(root,name,p)
    b=p[0].read_bytes()
    if pin:assert sha(b)==pin,("HASH_MISMATCH",name)
    return json.loads(b),sha(b)
def points():return list(itertools.product((0,1),repeat=3))
def mask(p):return sum(v<<i for i,v in enumerate(p))
def rotate(p,axis,layer):
    # Quarter turn of one 2x2 face of the information-mask cube.
    if p[axis]!=layer:return p
    i,j=[i for i in range(3) if i!=axis];q=list(p);q[i],q[j]=1-p[j],p[i]
    return tuple(q)
def cube_checks():
    import topa
    cells={p:{"mask":mask(p),"roles":tuple(i for i,b in enumerate(p) if b),"identity":sha(str(p).encode())} for p in points()}
    checks=0
    for axis in range(3):
        for layer in (0,1):
            q=cells.copy()
            for _ in range(4):q={rotate(p,axis,layer):v for p,v in q.items()}
            assert q==cells;checks+=1
            q={rotate(p,axis,layer):v for p,v in cells.items()}
            assert len(q)==8 and sorted(v["identity"] for v in q.values())==sorted(v["identity"] for v in cells.values())
            # Recover canonical source coordinates; no hidden feature is unmasked.
            assert {tuple((v["mask"]>>i)&1 for i in range(3)):v for v in q.values()}==cells
            checks+=1
    clauses=[topa.clause_for_falsifying_pattern(p) for p in points()]
    assert all(topa.disjoint(a,b) for a,b in itertools.combinations(clauses,2))
    assert sum(topa.cube_size(3,c) for c in clauses)==8
    assert not topa.disjoint((1,2),(2,3))
    return {"rotation_and_identity_checks":checks,"topa_disjoint_pairs":28,"overlap_refused":True,"source":"original TOPA finite predicate","cube_scope":"mask lattice; rotations are reversible re-indexing, not additional evidence"}
def rows(rep):
    t=rep["r2_4_causal_transfer"];assert t["rollback_exact"] and not t["retention_losses"]
    out=[]
    for i,q in enumerate(t["cases"]):
        b=q["baseline"]
        # Only baseline observations, never append/fault truth or patched trace.
        vals=(float(b["fault_count"]>0),float(bool(b["errors"])),float(len(b["trace"])>=4))
        y=int(q["patched"]["correct"])-int(b["correct"]);assert y in (0,1)
        out.append({"id":i,"v":vals,"base":int(b["correct"]),"treated":int(q["patched"]["correct"]),"gain":y})
    return out
def observation(v,m):
    return tuple(v[i] if m&(1<<i) else None for i in range(3))
def feats(v,m,interactions):
    bits=[float(bool(m&(1<<i))) for i in range(3)]
    a=[float(v[i]) if bits[i] else 0. for i in range(3)]
    assert all(v[i] is not None for i in range(3) if bits[i])
    z=[1.]+bits+a
    if interactions:
        # Interactions in canonical coordinates, explicit missingness.
        z += [a[i]*a[j] for i,j in itertools.combinations(range(3),2)]
        z += [a[0]*a[1]*a[2]]
        z += [a[i]*bits[j] for i in range(3) for j in range(3) if i!=j]
    return z
def sig(x):return 1/(1+math.exp(-max(-40.,min(40.,x))))
def pred(w,v,m,interactions):
    return sig(sum(a*b for a,b in zip(w,feats(v,m,interactions))))
def train_head(rr,seed,interactions):
    rng=random.Random(seed);dim=len(feats((0.,0.,0.),7,interactions))
    w=[rng.uniform(-.1,.1) for _ in range(dim)];before=w[:]
    samples=[(feats(q["v"],m,interactions),q["gain"]) for q in rr for m in range(8)]
    start=time.perf_counter()
    for _ in range(250):
        g=[0.]*dim
        for x,y in samples:
            e=sig(sum(a*b for a,b in zip(w,x)))-y
            for k in range(dim):g[k]+=e*x[k]
        for k in range(dim):w[k]-=.8*(g[k]/len(samples)+.0001*w[k])
    assert before!=w
    return {"before":before,"weights":w,"parameters":dim,"gradient_examples":250*len(samples),"seconds":time.perf_counter()-start}
def choose(w,obs,m,history,interactions,adaptive):
    p=pred(w,obs,m,interactions)
    stop=max(0.,p-PATCH)
    best=(stop,None,p>PATCH)
    if not adaptive:return best
    matching=[q for q in history if observation(q["v"],m)==obs]
    if not matching:return best
    # Predict possible acquired values from training only, then bounded lookahead.
    for i in (1,2):
        if m&(1<<i):continue
        cnt={v:sum(q["v"][i]==v for q in matching) for v in (0.,1.)}
        val=-COST[i]
        for v,n in cnt.items():
            if n:
                nxt=list(obs);nxt[i]=v
                val+=n/len(matching)*choose(w,tuple(nxt),m|(1<<i),history,interactions,True)[0]
        if val>best[0]+1e-9:best=(val,i,False)
    return best
def eval_policy(rr,history,w,interactions,mode):
    t=time.perf_counter();out=[]
    for q in rr:
        m={"none":1,"A":3,"B":5,"AB":7,"adaptive":1,"always_patch":1}[mode]
        queries=0
        if mode=="adaptive":
            for _ in range(3):
                _,i,take=choose(w,observation(q["v"],m),m,history,interactions,True)
                if i is None:break
                assert not m&(1<<i);m|=1<<i
            else:raise AssertionError("BUDGET")
        elif mode=="always_patch":take=True
        else:take=pred(w,observation(q["v"],m),m,interactions)>PATCH
        queries=sum(bool(m&(1<<i)) for i in (1,2));assert queries<=2
        y=q["treated"] if take else q["base"]
        u=y-PATCH*take-sum(COST[i] for i in (1,2) if m&(1<<i))
        out.append({"id":q["id"],"mask":m,"queries":queries,"take":take,"success":y,"utility":u,"loss":int(take and q["treated"]<q["base"])})
    return {"n":len(out),"success":sum(a["success"] for a in out),"queries":sum(a["queries"] for a in out),"interventions":sum(a["take"] for a in out),"net_utility":sum(a["utility"] for a in out)/len(out),"retention_losses":sum(a["loss"] for a in out),"seconds":time.perf_counter()-t,"decisions":out}
MODES=("none","A","B","AB","adaptive","always_patch")
def brier(rr,w,interactions):
    return sum((pred(w,observation(q["v"],m),m,interactions)-q["gain"])**2 for q in rr for m in range(8))/(8*len(rr))
def metrics(rr,tr,w,interactions):
    d={mode:eval_policy(rr,tr,w,interactions,mode) for mode in MODES}
    u={k:v["net_utility"] for k,v in d.items()}
    return {"policies":d,"brier":brier(rr,w,interactions),"factorial_interaction":u["AB"]-u["A"]-u["B"]+u["none"]}
def parent_policy(rep,parent):
    import agape_autonomous_value_r27 as old
    return old.evaluate(parent,old.rows(rep),"neural",11)
def train():
    sys.path.insert(0,str(Path("native").resolve()))
    gates=cube_checks()
    p,h=read("parent27","freeze.json",PARENT)
    parents={}
    for a in p["forecasts"]:
        w,hh=read("parent27",f"after_{a['seed']}.json",a["after"]);parents[str(a["seed"])]=w
    tr=[];src={}
    for root,ss in (("history26",(113,157,199)),("history27",(223,269,307))):
        for seed in ss:
            q,hq=read(root,f"original_{seed}.json");assert q["seed"]==seed
            src[str(seed)]=hq
            if seed==307:va=rows(q)
            else:tr+=rows(q)
    dump("parents.json",parents)
    dump("train_rows.json",tr)
    forecasts=[]
    for seed in SEEDS:
        arms={}
        for name,inter in (("additive",False),("rubik",True)):
            a=train_head(tr,seed,inter);before=dump(f"{name}_before_{seed}.json",a.pop("before"));after=dump(f"{name}_after_{seed}.json",a["weights"])
            assert before!=after
            arms[name]={"before":before,"after":after,"parameters":a["parameters"],"gradient_examples":a["gradient_examples"],"seconds":a["seconds"],"validation":metrics(va,tr,a["weights"],inter)}
        forecasts.append({"seed":seed,"arms":arms})
    f={"run":os.getenv("GITHUB_RUN_ID"),"parent27_freeze":h,"parent_weight_hashes":{str(a["seed"]):a["after"] for a in p["forecasts"]},"train_sha":sha((OUT/"train_rows.json").read_bytes()),"parents_sha":sha((OUT/"parents.json").read_bytes()),"source":src,"train_n":len(tr),"validation_n":len(va),"test_seeds":TEST,"cube":gates,"forecasts":forecasts,"costs":{"patch":PATCH,"queries":COST},"independent_witness":False}
    dump("freeze.json",f);print(json.dumps({k:v for k,v in f.items() if k!="forecasts"},sort_keys=True))
def test():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID") and tuple(f["test_seeds"])==TEST
    tr,_=read("frozen","train_rows.json",f["train_sha"]);parents,_=read("frozen","parents.json",f["parents_sha"])
    sys.path.insert(0,str(Path("original/tools").resolve()))
    import monkey_patcher_r2_exam as original
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    rr=[]
    for seed in TEST:
        rep=original.exam(seed);dump(f"original_{seed}.json",rep);rr.append((seed,rep,rows(rep)))
    result=[]
    for a in f["forecasts"]:
        s=a["seed"]
        w={k:read("frozen",f"{k}_after_{s}.json",v["after"])[0] for k,v in a["arms"].items()}
        for ts,rep,qs in rr:
            d={k:metrics(qs,tr,v,k=="rubik") for k,v in w.items()}
            old=parent_policy(rep,parents[str(s)])
            rub=d["rubik"]["policies"]["adaptive"];base=d["additive"]["policies"]["adaptive"]
            row={"seed":s,"test_seed":ts,"arms":d,"r27":old,"beats_parent":rub["net_utility"]>old["net_utility"]+1e-9,"beats_additive":rub["net_utility"]>base["net_utility"]+1e-9,"positive_interaction":d["rubik"]["factorial_interaction"]>1e-9,"retention":rub["retention_losses"]==0}
            result.append(row)
            print(json.dumps({"seed":s,"test_seed":ts,"arms":{k:{"brier":v["brier"],"interaction":v["factorial_interaction"],"policies":{n:{a:b for a,b in m.items() if a!="decisions"} for n,m in v["policies"].items()}} for k,v in d.items()},"r27":{a:b for a,b in old.items() if a!="decisions"}},sort_keys=True))
    r={"status":"RUBIK_MASK_CUBE__SCIENTIFIC_HOLD","freeze_sha256":h,"cube":f["cube"],"results":result,"beats_parent_all":all(x["beats_parent"] for x in result),"beats_additive_all":all(x["beats_additive"] for x in result),"positive_interaction_all":all(x["positive_interaction"] for x in result),"retention_all":all(x["retention"] for x in result),"promoted":False,"GS_delta_awarded":0,"limitations":["controlled original ModuleIntegrator traces, same family, new seeds","masked observation replay not live retrieval","original TOPA finite disjointness executed; E94, Retina, AKINATOR and RAINBOW are design inspiration only","rotations preserve role identity but do not create evidence; utility comes from learned mask search","cost proxy .02 split across two trace views, not measured billing","no independent EGO/SNAP or AIFC witness; no native organ federation or backbone transfer"]}
    dump("result.json",r);print(json.dumps({k:v for k,v in r.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":train,"test":test}[sys.argv[1]]()
