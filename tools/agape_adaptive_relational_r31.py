"""R3.1 adaptive model-order selection, strictly support-only estimates.
Original R3.0 and restored trend predictor exercised; no live organ federation.
"""
import hashlib,itertools,json,math,os,random,sys,time
from pathlib import Path
import agape_emergent_knowledge_r30 as old
OUT=Path("r31-evidence")
PARENT="8afbe93e51262bec1e977bdf92826dd8e9b76849c3bd1ffdd22e3f07aef05e50"
MODES=("majority","additive","pair","rubik")
FAMILIES=tuple(old.FAMILIES)+("graph_fork","graph_triangle")
SEEDS=(701,743,787)
COST=old.COST
RULES=[{"name":"pair_fixed","penalty":0.,"trend":0.},{"name":"cv_plain","penalty":0.,"trend":0.},{"name":"cv_simplify","penalty":.025,"trend":0.},{"name":"cv_simplify_strong","penalty":.06,"trend":0.},{"name":"cv_trend","penalty":.025,"trend":.25}]
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):return old.read(root,name,pin)
def episode(family,seed,mods):
    if family in old.FAMILIES:
        sp,qp,oracle,active=old.episode(family,seed)
        return sp,qp,lambda v:oracle(v,mods),active
    rng=random.Random(seed);perm=rng.sample(range(4),4);flips=[rng.randrange(2) for _ in range(4)]
    ids=[str(x) for x in rng.sample(range(1,1000000),7)]
    pts=old.POINTS[:];rng.shuffle(pts)
    possible=[(0,1),(1,2),(1,3),(2,3)] if family=="graph_fork" else [(0,1),(1,3),(0,2),(2,1)]
    def oracle(v):
        bits=[v[perm[i]]^flips[i] for i in range(4)]
        edges=[{"source":ids[i],"target":ids[j]} for bit,(i,j) in zip(bits,possible) if bit]
        return int(mods[2].shortest_path({"nodes":[{"id":v} for v in ids],"edges":edges},ids[0],ids[3],max_edges=3)["found"])
    return pts[:12],pts[12:],oracle,perm
def model(support,mode,reg,seed):
    if mode=="majority":
        p=(sum(y for _,y in support)+.5)/(len(support)+1)
        return {"mode":mode,"terms":[()],"weights":[math.log(p/(1-p))],"steps":0}
    return old.fit(support,mode,reg[mode],seed)
def retention():
    p,h=read("parent30","freeze.json",PARENT)
    rep,_=read("history30","result.json");assert rep["freeze_sha256"]==h
    count=0;weights=0
    for row in rep["results"]:
        obj,rh=read("history30",f"forecast_{row['episode']}.json",row["forecast_sha256"])
        for m,head in obj["models"].items():
            assert sha(old.canon(head["weights"]))==head["after_sha"]
            pred=old.predict(head,[tuple(v) for v in obj["query"]])
            assert json.loads(json.dumps(pred))==obj["predictions"][m]
            got=old.score(pred,row["truth"]);ref=row["metrics"][m]
            for k in got:assert abs(got[k]-ref[k])<1e-12,(row["episode"],m,k)
            weights+=1;count+=1
    assert count==360
    return p["selected"],{"status":"R30_FROZEN_REPLAY_PASS","comparisons":count,"verified_weight_sets":weights,"backbone_transfer":False}
def estimates(support,reg,seed):
    from metric_trend_forecaster import MetricTrendForecaster
    rows={}
    # Identical shuffled folds across modes; no query examples or relation tags used.
    rng=random.Random(seed+9187);idx=list(range(len(support)));rng.shuffle(idx)
    for mode in MODES:
        fold=[];forecast=MetricTrendForecaster()
        for i in range(3):
            val=set(idx[i*4:(i+1)*4]);tr=[x for j,x in enumerate(support) if j not in val];va=[x for j,x in enumerate(support) if j in val]
            head=model(tr,mode,reg,seed+i)
            pp=old.predict(head,[v for v,y in va]);sc=old.score(pp,[y for v,y in va])
            fold.append(sc)
        # Trend across increasing sample sizes on a fixed validation fold (not fold-order extrapolation).
        val=set(idx[:4]);train=[x for j,x in enumerate(support) if j not in val];va=[x for j,x in enumerate(support) if j in val]
        receipts=[]
        for n in (4,6,8):
            h=model(train[:n],mode,reg,seed+321)
            sc=old.score(old.predict(h,[v for v,y in va]),[y for v,y in va])
            receipts.append(forecast.step(sc["adaptive_utility"],sc["brier"]))
        rows[mode]={"cv_utility":sum(x["adaptive_utility"] for x in fold)/3,"cv_brier":sum(x["brier"] for x in fold)/3,"trend":max(-.16,min(1.,receipts[-1]["predicted_score"])),"trend_receipts":receipts,"complexity":len(old.basis(mode)) if mode!="majority" else 1}
    return rows
def select(est,rule):
    if rule["name"]=="pair_fixed":return "pair"
    def value(m):
        x=est[m]
        return (1-rule["trend"])*x["cv_utility"]+rule["trend"]*x["trend"]-rule["penalty"]*math.log2(x["complexity"])
    return max(MODES,key=lambda m:(value(m),-est[m]["cv_brier"],-est[m]["complexity"]))
def prepare(sp,qp,oracle,reg,seed):
    support=[(v,oracle(v)) for v in sp]
    est=estimates(support,reg,seed)
    heads={m:model(support,m,reg,seed) for m in MODES}
    pred={m:old.predict(h,qp) for m,h in heads.items()}
    return support,est,heads,pred
def calibrate():
    reg,ret=retention();mods=old.native("native")
    acc={r["name"]:[] for r in RULES}
    # Development excludes graph_fork and graph_triangle.
    for fi,f in enumerate(old.FAMILIES):
        for i in range(8):
            seed=94100+fi*100+i
            sp,qp,oracle,_=episode(f,seed,mods)
            _,est,_,pred=prepare(sp,qp,oracle,reg,seed)
            ys=[oracle(v) for v in qp]
            for rule in RULES:
                m=select(est,rule);acc[rule["name"]].append(old.score(pred[m],ys)["adaptive_utility"])
    summary=[{"rule":r,"mean_utility":sum(acc[r["name"]])/len(acc[r["name"]])} for r in RULES]
    best=max(summary,key=lambda x:x["mean_utility"])["rule"]
    f={"schema":"janus.agape.r31.freeze.v1","run":os.getenv("GITHUB_RUN_ID"),"parent":PARENT,"retention":ret,"regularization":reg,"development":summary,"selected_rule":best,"test_seeds":SEEDS,"families":FAMILIES,"episodes_per_family_seed":6,"independent_witness":False,"cost_proxy":COST}
    dump("freeze.json",f);print(json.dumps(f,sort_keys=True))
def forecast():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID")
    mods=old.native("frozen/native");rows=[]
    for s in SEEDS:
        for fi,family in enumerate(FAMILIES):
            for i in range(6):
                seed=s*10000+fi*100+i
                sp,qp,oracle,active=episode(family,seed,mods)
                support,est,heads,pred=prepare(sp,qp,oracle,f["regularization"],seed)
                chosen=select(est,f["selected_rule"])
                choices={r["name"]:select(est,r) for r in RULES}
                row={"seed":seed,"family":family,"support":support,"query":qp,"estimates":est,"heads":heads,"predictions":pred,"selected":chosen,"shadow_choices":choices}
                rh=dump(f"forecast_{seed}.json",row)
                rows.append({"seed":seed,"family":family,"sha256":rh})
    manifest={"run":os.getenv("GITHUB_RUN_ID"),"freeze_sha256":h,"forecasts":rows,"query_labels_evaluated":False}
    dump("forecast_manifest.json",manifest);print(json.dumps({"count":len(rows),"manifest_sha256":sha((OUT/"forecast_manifest.json").read_bytes())}))
def exam():
    f,h=read("frozen","freeze.json");m,mh=read("predictions","forecast_manifest.json")
    assert m["run"]==f["run"]==os.getenv("GITHUB_RUN_ID") and m["freeze_sha256"]==h and not m["query_labels_evaluated"]
    mods=old.native("frozen/native");results=[]
    for a in m["forecasts"]:
        row,rh=read("predictions",f"forecast_{a['seed']}.json",a["sha256"])
        sp,qp,oracle,active=episode(a["family"],a["seed"],mods)
        assert [list(v) for v in qp]==row["query"]
        assert [[list(v),oracle(v)] for v in sp]==row["support"]
        assert select(row["estimates"],f["selected_rule"])==row["selected"]
        ys=[oracle(v) for v in qp]
        scores={k:old.score(v,ys) for k,v in row["predictions"].items()}
        scores["adaptive"]=scores[row["selected"]]
        for name,chosen in row["shadow_choices"].items():scores["shadow_"+name]=scores[chosen]
        results.append({"seed":a["seed"],"family":a["family"],"selected":row["selected"],"forecast_sha256":rh,"truth":ys,"scores":scores,"forecast_error":abs(row["estimates"][row["selected"]]["cv_utility"]-scores["adaptive"]["adaptive_utility"])})
    def summarize(rs):
        out={}
        for mode in rs[0]["scores"]:
            vals=[r["scores"][mode] for r in rs];n=sum(x["n"] for x in vals)
            out[mode]={"accuracy":sum(x["adaptive_correct"] for x in vals)/n,"utility":sum(x["adaptive_utility"] for x in vals)/len(vals),"queries_per_case":sum(x["queries"] for x in vals)/n,"mean_brier":sum(x["brier"] for x in vals)/len(vals)}
        return out
    agg=summarize(results);groups={f:summarize([r for r in results if r["family"]==f]) for f in FAMILIES}
    counts={m:sum(r["selected"]==m for r in results) for m in MODES}
    gain=agg["adaptive"]["utility"]-agg["pair"]["utility"]
    family_guard=all(g["adaptive"]["utility"]>=g["pair"]["utility"]-1e-12 for g in groups.values())
    report={"status":"ADAPTIVE_RELATION_SELECTION__SCIENTIFIC_HOLD","freeze_sha256":h,"forecast_manifest_sha256":mh,"retention":f["retention"],"selected_rule":f["selected_rule"],"episodes":len(results),"test_points":4*len(results),"aggregate":agg,"families":groups,"selected_counts":counts,"forecast_mae":sum(x["forecast_error"] for x in results)/len(results),"gain_over_pair":gain,"family_no_regression":family_guard,"promotion_candidate":gain>0 and family_guard,"promoted":False,"GS_delta_awarded":0,"limitations":["generated fixtures evaluated by original predicates; binary support; no production knowledge","model-order choices predeclared; CV costs measured only as query proxy; actual extra training cost not matched","restored MetricTrendForecaster executed as advisory trend, not full native TACHYON","shadow rules evaluated only for diagnostics, no post-exam reselection","frozen R3.0 replay not joint backbone learning","separate forecast and exam runners but same repository, not independent EGO/SNAP or AIFC","no live BEETLE/SIMPTOMAT/FLOW/KEY/AUTODIDACT federation"],"results":results}
    dump("result.json",report);print(json.dumps({k:v for k,v in report.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":calibrate,"forecast":forecast,"test":exam}[sys.argv[1]]()
