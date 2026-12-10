"""R3.2 predictive relational homeostasis, adapted from GRAF R1.2.
Frozen statistical and neural risk/gain forecasts, parent pair fallback, fresh outcome scoring.
No LoRA transplant, live organ federation, or independent scientific certification.
"""
import hashlib,json,math,os,random,sys,time
from pathlib import Path
import agape_adaptive_relational_r31 as prev
import agape_emergent_knowledge_r30 as old
OUT=Path("r32-evidence")
PARENT="035f2674dc3bff13bc8aaed8db64ddfde4496af9546ea771143a26af6b28e317"
MANIFEST="e799a20bf6b84ca64eca3b0ef1832b8cdf87474f44e0aae8fe480d2b27a80e66"
SOURCE="7c21d53b9a4738d3383a47ba03bb6afab29a9c5f"
ALTS=("majority","additive","rubik")
MODELS=("zero","cv","mean","linear","mlp")
POLICIES=("pair","reactive","point","guarded")
SEEDS=(811,853,907)
FAMILIES=prev.FAMILIES+("graph_diamond_tail",)
RISK_LIMIT=.10
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):return old.read(root,name,pin)
def episode(family,seed,mods):
    if family in prev.FAMILIES:return prev.episode(family,seed,mods)
    rng=random.Random(seed);perm=rng.sample(range(4),4);flips=[rng.randrange(2) for _ in range(4)]
    ids=[str(x) for x in rng.sample(range(1,1000000),6)];pts=old.POINTS[:];rng.shuffle(pts)
    def oracle(v):
        bits=[v[perm[i]]^flips[i] for i in range(4)]
        edges=[{"source":ids[i],"target":ids[j]} for bit,(i,j) in zip(bits,((0,1),(0,2),(1,2),(2,3))) if bit]
        return int(mods[2].shortest_path({"nodes":[{"id":v} for v in ids],"edges":edges},ids[0],ids[3],max_edges=3)["found"])
    return pts[:12],pts[12:],oracle,perm
def feature(est,support,mode):
    a=est[mode];p=est["pair"]
    return [float(mode==k) for k in ALTS]+[a["cv_utility"],p["cv_utility"],a["cv_utility"]-p["cv_utility"],a["cv_brier"],p["cv_brier"],a["cv_brier"]-p["cv_brier"],a["trend"]-p["trend"],sum(y for _,y in support)/len(support)]
def outcome(pred,ys,mode):
    a=old.score(pred[mode],ys);p=old.score(pred["pair"],ys)
    loss=sum(b["adaptive"]==y and c["adaptive"]!=y for b,c,y in zip(pred["pair"],pred[mode],ys))/len(ys)
    return [a["adaptive_utility"]-p["adaptive_utility"],loss]
def historical():
    f,h=read("parent31","freeze.json",PARENT);m,mh=read("history31pred","forecast_manifest.json",MANIFEST)
    rep,_=read("history31","result.json");assert rep["freeze_sha256"]==h and rep["forecast_manifest_sha256"]==mh and m["freeze_sha256"]==h
    rows=[];comparisons=0
    for a in m["forecasts"]:
        row,rh=read("history31pred",f"forecast_{a['seed']}.json",a["sha256"])
        ref=next(x for x in rep["results"] if x["seed"]==a["seed"]);assert ref["forecast_sha256"]==rh
        for mode,head in row["heads"].items():
            if mode!="majority":assert sha(old.canon(head["weights"]))==head["after_sha"]
            pp=old.predict(head,[tuple(v) for v in row["query"]]);assert json.loads(json.dumps(pp))==row["predictions"][mode]
            got=old.score(pp,ref["truth"])
            for k,v in got.items():assert abs(v-ref["scores"][mode][k])<1e-12
            comparisons+=1
        for mode in ALTS:
            rows.append({"seed":a["seed"]//10000,"mode":mode,"x":feature(row["estimates"],row["support"],mode),"y":outcome(row["predictions"],ref["truth"],mode)})
    assert comparisons==504 and len(rows)==378
    return f,rows,{"comparisons":comparisons,"parent_forecasts":126,"verified_parent_heads":504,"backbone_transfer":False}
def fit(rows):
    d=len(rows[0]["x"]);mu=[sum(r["x"][j] for r in rows)/len(rows) for j in range(d)]
    sd=[max(.05,math.sqrt(sum((r["x"][j]-mu[j])**2 for r in rows)/len(rows))) for j in range(d)]
    data=[([(x-m)/s for x,m,s in zip(r["x"],mu,sd)],r["y"]) for r in rows]
    means={k:[sum(r["y"][j] for r in rows if r["mode"]==k)/sum(r["mode"]==k for r in rows) for j in range(2)] for k in ALTS}
    linear=[[0.]*(d+1) for _ in range(2)]
    rng=random.Random(13601);hidden=[[rng.uniform(-.15,.15) for _ in range(d+1)] for _ in range(8)];output=[[rng.uniform(-.15,.15) for _ in range(9)] for _ in range(2)]
    before=sha(old.canon([hidden,output]))
    # Linear ridge and small two-target MLP, only on historical measured outcomes.
    for _ in range(400):
        for x,y in data:
            z=x+[1.]
            for j in range(2):
                e=sum(a*b for a,b in zip(linear[j],z))-y[j]
                for i in range(d+1):linear[j][i]-=.003*(e*z[i]+.002*linear[j][i])
            h=[math.tanh(sum(a*b for a,b in zip(w,z))) for w in hidden]+[1.]
            e=[sum(a*b for a,b in zip(w,h))-t for w,t in zip(output,y)]
            g=[(1-h[i]**2)*sum(e[j]*output[j][i] for j in range(2)) for i in range(8)]
            for j in range(2):
                for i in range(9):output[j][i]-=.003*(e[j]*h[i]+.002*output[j][i])
            for j in range(8):
                for i in range(d+1):hidden[j][i]-=.003*(g[j]*z[i]+.002*hidden[j][i])
    after=sha(old.canon([hidden,output]));assert before!=after
    return {"mu":mu,"sd":sd,"means":means,"linear":linear,"hidden":hidden,"output":output,"mlp_before":before,"mlp_after":after,"updates":400*len(rows)}
def candidates(m,x,mode):
    z=[(a-b)/c for a,b,c in zip(x,m["mu"],m["sd"])]+[1.]
    h=[math.tanh(sum(a*b for a,b in zip(w,z))) for w in m["hidden"]]+[1.]
    values={"zero":[0.,0.],"cv":[x[5],max(0.,-x[5])],"mean":m["means"][mode],"linear":[sum(a*b for a,b in zip(w,z)) for w in m["linear"]],"mlp":[sum(a*b for a,b in zip(w,h)) for w in m["output"]]}
    return {k:[max(-1.16,min(1.16,v[0])),max(0.,min(1.,v[1]))] for k,v in values.items()}
def predict(m,bound,x,mode):
    v=candidates(m,x,mode)
    return [v[bound["selected"][j]][j] for j in range(2)]
def train():
    parent,rows,ret=historical()
    fitrows=[r for r in rows if r["seed"]==701];val=[r for r in rows if r["seed"]==743];cal=[r for r in rows if r["seed"]==787]
    assert len(fitrows)==len(val)==len(cal)==126
    m=fit(fitrows)
    errors={k:[sum(abs(candidates(m,r["x"],r["mode"])[k][j]-r["y"][j]) for r in val)/len(val) for j in range(2)] for k in MODELS}
    selected=[min(MODELS,key=lambda k:errors[k][j]) for j in range(2)]
    bound={"selected":selected,"validation_mae":errors}
    # Separate calibration split: one-sided empirical error, NOT calibrated confidence.
    residual=[[predict(m,bound,r["x"],r["mode"])[0]-r["y"][0],r["y"][1]-predict(m,bound,r["x"],r["mode"])[1]] for r in cal]
    # Per-mode margins prevent pooling distinct intervention risks.
    margins={}
    for k in ALTS:
        rr=[v for v,r in zip(residual,cal) if r["mode"]==k]
        margins[k]=[max(0.,sorted(v[j] for v in rr)[math.ceil(.9*len(rr))-1]) for j in range(2)]
    bound["margins"]=margins
    ms=dump("risk_model.json",m);dump("historical_rows.json",rows)
    f={"run":os.getenv("GITHUB_RUN_ID"),"parent31":PARENT,"parent_manifest":MANIFEST,"graf_reference":{"repo":"Hawkar-usls/Janus-Demiurge","commit":SOURCE,"path":"tools/graf_predictive_plasticity_r12.py","run":48549235535,"adaptation":"per-target model selection, disjoint residual margin and pair fallback; not executing GRAF LoRA code"},"retention":ret,"regularization":parent["regularization"],"split":{"fit":126,"selection":126,"margin":126},"bound":bound,"risk_limit":RISK_LIMIT,"model_sha":ms,"test_seeds":SEEDS,"families":FAMILIES}
    dump("freeze.json",f);print(json.dumps(f,sort_keys=True))
def decide(row,model,bound):
    values={}
    for mode in ALTS:
        p=predict(model,bound,feature(row["estimates"],row["support"],mode),mode)
        margin=bound["margins"][mode];values[mode]={"gain":p[0],"loss_risk":p[1],"gain_lower":p[0]-margin[0],"risk_upper":p[1]+margin[1]}
    point=[k for k,v in values.items() if v["gain"]>0 and v["loss_risk"]<=RISK_LIMIT]
    safe=[k for k,v in values.items() if v["gain_lower"]>0 and v["risk_upper"]<=RISK_LIMIT]
    return {"pair":"pair","reactive":prev.select(row["estimates"],{"name":"cv_plain","penalty":0.,"trend":0.}),"point":max(point,key=lambda k:values[k]["gain"]) if point else "pair","guarded":max(safe,key=lambda k:values[k]["gain_lower"]) if safe else "pair"},values
def forecast():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID")
    model,_=read("frozen","risk_model.json",f["model_sha"]);mods=old.native("frozen/native");manifest=[]
    for seed in SEEDS:
        for fi,family in enumerate(FAMILIES):
            for i in range(4):
                s=seed*10000+fi*100+i;sp,qp,oracle,_=episode(family,s,mods)
                support,est,heads,pred=prev.prepare(sp,qp,oracle,f["regularization"],s)
                row={"seed":s,"family":family,"support":support,"query":qp,"estimates":est,"heads":heads,"predictions":pred}
                row["choices"],row["forecasts"]=decide(row,model,f["bound"])
                rh=dump(f"forecast_{s}.json",row);manifest.append({"seed":s,"family":family,"sha256":rh})
    p={"run":f["run"],"freeze_sha256":h,"forecasts":manifest,"query_labels_evaluated":False}
    ph=dump("forecast_manifest.json",p);print(json.dumps({"count":len(manifest),"manifest_sha256":ph}))
def exam():
    f,h=read("frozen","freeze.json");m,mh=read("predictions","forecast_manifest.json");assert m["run"]==f["run"]==os.getenv("GITHUB_RUN_ID") and m["freeze_sha256"]==h and not m["query_labels_evaluated"]
    model,_=read("frozen","risk_model.json",f["model_sha"]);mods=old.native("frozen/native");rows=[]
    for a in m["forecasts"]:
        row,rh=read("predictions",f"forecast_{a['seed']}.json",a["sha256"])
        sp,qp,oracle,_=episode(a["family"],a["seed"],mods)
        assert [list(v) for v in qp]==row["query"] and [[list(v),oracle(v)] for v in sp]==row["support"]
        assert decide(row,model,f["bound"])==(row["choices"],row["forecasts"])
        ys=[oracle(v) for v in qp]
        actual={k:outcome(row["predictions"],ys,k) for k in ALTS}
        metrics={k:old.score(row["predictions"][mode],ys)|{"switched":mode!="pair","lost":0 if mode=="pair" else round(actual[mode][1]*len(ys))} for k,mode in row["choices"].items()}
        rows.append({"family":a["family"],"seed":a["seed"],"forecast_sha256":rh,"choices":row["choices"],"metrics":metrics,"actual":actual,"forecasts":row["forecasts"]})
    def summary(rs):
        return {k:{"utility":sum(r["metrics"][k]["adaptive_utility"] for r in rs)/len(rs),"accuracy":sum(r["metrics"][k]["adaptive_correct"] for r in rs)/(4*len(rs)),"queries":sum(r["metrics"][k]["queries"] for r in rs),"lost_pair_correct":sum(r["metrics"][k]["lost"] for r in rs),"switches":sum(r["metrics"][k]["switched"] for r in rs)} for k in POLICIES}
    agg=summary(rows);groups={k:summary([r for r in rows if r["family"]==k]) for k in FAMILIES}
    err=[sum(abs(r["forecasts"][k][("gain","loss_risk")[j]]-r["actual"][k][j]) for r in rows for k in ALTS)/(len(rows)*len(ALTS)) for j in range(2)]
    possible=sum(any(v[0]>0 and v[1]==0 for v in r["actual"].values()) for r in rows)
    selected=agg["guarded"]["switches"];gain=agg["guarded"]["utility"]-agg["pair"]["utility"]
    report={"status":"PREDICTIVE_RELATIONAL_HOMEOSTASIS__SCIENTIFIC_HOLD","freeze_sha256":h,"forecast_manifest_sha256":mh,"episodes":len(rows),"test_points":4*len(rows),"aggregate":agg,"families":groups,"forecast_mae":err,"safe_positive_opportunity_episodes":possible,"guarded_switches":selected,"gain_over_pair":gain,"family_no_regression":all(v["guarded"]["utility"]>=v["pair"]["utility"]-1e-12 for v in groups.values()),"retention":f["retention"],"promoted":False,"GS_delta_awarded":0,"limitations":["GRAF R1.2 strategy adapted, not original LoRA weights or runtime integrated","historical 126 episodes split into three seed groups, correlated intervention rows","empirical residual margin, no confidence guarantee","generated binary fixtures; one new graph topology, no production knowledge","query proxy ignores extra training/forecast compute cost","separate runners not independent EGO/SNAP or AIFC","no live organ federation or backbone transfer"],"results":rows}
    dump("result.json",report);print(json.dumps({k:v for k,v in report.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":train,"forecast":forecast,"test":exam}[sys.argv[1]]()
