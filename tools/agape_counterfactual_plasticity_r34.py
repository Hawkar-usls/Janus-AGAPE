"""R3.4 per-decision counterfactual routing using only observations acquired by pair.
FUNDAMENTUM E94 boundary feasibility and invariant-preserving switches as fresh family.
No production or independent scientific admission.
"""
import hashlib,itertools,json,math,os,random,sys
from pathlib import Path
import agape_selective_predictive_plasticity_r33 as r33
import agape_adaptive_relational_r31 as prev
import agape_emergent_knowledge_r30 as old
OUT=Path("r34-evidence")
PARENT="f097d98b2834cf047b5d16dcef28b5135ed430047a0ba37c90fc2338bcd4b7ad"
MANIFEST="59813b1add501a050c91e31267ceba2f17c9c6401c69f018cff0332769bb5db4"
SEEDS=(1051,1091,1123)
FAMILIES=r33.FAMILIES+("fundamentum_e94_boundary",)
ALTS=("majority","additive","rubik")
MODES=("pair","agreement","confidence","linear","mlp","selected","shadow")
E94_STATES=None
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):return old.read(root,name,pin)
def fundamentum(mods):
    global E94_STATES
    if E94_STATES is not None:return E94_STATES
    e=mods[1];start=tuple(frozenset(x) for x in e.CLUSTER_CUBICS)
    assert e.c4free(start) and e.raw_family(start)==e.RAW7 and e.preserves_target6(start)
    states=[start]
    for nb in e.switch_neighbors(start):
        if e.preserves_target6(nb):
            assert e.c4free(nb) and e.raw_family(nb)==e.RAW7
            assert e.canonical(nb)!=e.canonical(start)
            states.append(nb)
            if len(states)==7:break
    assert len(states)==7
    # Verify reverse edge for each actual preserving neighbor.
    for nb in states[1:]:
        assert any(e.canonical(x)==e.canonical(start) for x in e.switch_neighbors(nb))
    E94_STATES=states
    return states
def episode(family,seed,mods):
    if family!="fundamentum_e94_boundary":return r33.episode(family,seed,mods)
    e=mods[1];states=fundamentum(mods);rng=random.Random(seed)
    st=states[rng.randrange(len(states))];fixed=rng.randrange(5);bit=rng.randrange(2)
    ports=[i for i in range(5) if i!=fixed];rng.shuffle(ports);flips=[rng.randrange(2) for _ in range(4)]
    pts=old.POINTS[:];rng.shuffle(pts)
    def oracle(v):
        mask=bit<<fixed
        for i,p in enumerate(ports):mask|=(v[i]^flips[i])<<p
        return int(e.feasible_mask(st,mask))
    return pts[:12],pts[12:],oracle,ports
def case_features(row):
    # Execute the reference acquisition route. Alternative predictions see only its observed bits.
    heads=row["heads"];allp={k:old.probabilities(h) for k,h in heads.items()}
    base=row["predictions"]["pair"];rows=[]
    for p in base:
        v=tuple(p["v"]);asked=p["asked"];obs=[v[i] if i in asked else None for i in range(4)]
        matching=[q for q in old.POINTS if all(a is None or a==b for a,b in zip(obs,q))]
        probs={k:sum(table[q] for q in matching)/len(matching) for k,table in allp.items()}
        b=p["adaptive"];bp=probs["pair"];options=[]
        # Label proposals differ from base; alternatives cannot acquire additional information.
        for k in ALTS:
            ap=probs[k];y=int(ap>=.5)
            if y==b:continue
            ep=row["estimates"];a=ep[k];pr=ep["pair"]
            support=[x for x,t in row["support"] if all(z is None or z==w for z,w in zip(obs,x))]
            matches=[t for x,t in row["support"] if all(z is None or z==w for z,w in zip(obs,x))]
            support_alt=(sum(t==y for t in matches)+.5)/(len(matches)+1)
            ft=[float(k==z) for z in ALTS]+[abs(ap-.5)*2,abs(bp-.5)*2,len(asked)/4,(a["cv_utility"]-pr["cv_utility"]),a["cv_brier"]-pr["cv_brier"],a["trend"]-pr["trend"],sum(t for _,t in row["support"])/len(row["support"]),support_alt,len(matches)/12,sum(int(q>=.5)==y for q in probs.values())/len(probs)]
            options.append({"mode":k,"answer":y,"features":ft,"alt_conf":abs(ap-.5)*2,"base_conf":abs(bp-.5)*2,"support_count":len(support),"support_alt":support_alt})
        rows.append({"v":list(v),"asked":asked,"base":b,"base_probability":bp,"options":options})
    return rows
def fit(rows,kind,seed=13601):
    # All options from one case share the same binary target (binary disagreement).
    # Weight each option by inverse option count, preventing repeated labels counting more.
    d=len(rows[0]["x"]);w=[0.]*(d+1);rng=random.Random(seed)
    h=[[rng.uniform(-.1,.1) for _ in range(d+1)] for _ in range(8)]
    out=[rng.uniform(-.1,.1) for _ in range(9)];before=sha(old.canon([w,h,out]))
    for _ in range(180):
        for r in rows:
            z=r["x"]+[1.];y=r["y"];weight=r["weight"]
            if kind=="linear":
                p=old.sig(sum(a*b for a,b in zip(w,z)));e=(p-y)*weight
                for i in range(len(w)):w[i]-=.018*(e*z[i]+.001*w[i])
            else:
                a=[math.tanh(sum(x*y for x,y in zip(u,z))) for u in h]+[1.]
                p=old.sig(sum(x*y for x,y in zip(a,out)));e=(p-y)*weight
                g=[e*out[i]*(1-a[i]**2) for i in range(8)]
                for i in range(9):out[i]-=.018*(e*a[i]+.001*out[i])
                for j in range(8):
                    for i in range(len(z)):h[j][i]-=.018*(g[j]*z[i]+.001*h[j][i])
    after=sha(old.canon([w,h,out]));assert before!=after
    return {"kind":kind,"w":w,"h":h,"out":out,"before":before,"after":after,"steps":180*len(rows)}
def prob(model,x):
    z=x+[1.]
    if model["kind"]=="linear":return old.sig(sum(a*b for a,b in zip(model["w"],z)))
    a=[math.tanh(sum(x*y for x,y in zip(u,z))) for u in model["h"]]+[1.]
    return old.sig(sum(x*y for x,y in zip(a,model["out"])))
def history(mods):
    f,h=read("parent33","freeze.json",PARENT);m,mh=read("history33pred","forecast_manifest.json",MANIFEST)
    rep,_=read("history33","result.json");assert rep["freeze_sha256"]==h and rep["forecast_manifest_sha256"]==mh
    parentmodel,_=read("parent33","risk_model.json",f["model_sha"])
    rows=[];count=0
    for a in m["forecasts"]:
        row,rh=read("history33pred",f"forecast_{a['seed']}.json",a["sha256"])
        ref=next(x for x in rep["results"] if x["seed"]==a["seed"]);assert ref["forecast_sha256"]==rh
        sp,qp,oracle,_=r33.episode(a["family"],a["seed"],mods)
        assert [list(v) for v in qp]==row["query"] and [[list(v),oracle(v)] for v in sp]==row["support"]
        for mode,head in row["heads"].items():
            if mode!="majority":assert sha(old.canon(head["weights"]))==head["after_sha"]
            assert json.loads(json.dumps(old.predict(head,qp)))==row["predictions"][mode];count+=1
        chk=r33.prepare(row,parentmodel,f)
        assert json.loads(json.dumps(chk))==[row[k] for k in ("choices","forecasts","certificate","tree","policies","shadow_choice")]
        ys=[oracle(v) for v in qp]
        for k,pp in row["policies"].items():
            got=old.score(pp,ys)
            for key,val in got.items():assert abs(val-ref["metrics"][k][key])<1e-12
        for c,y in zip(case_features(row),ys):
            rows.append(c|{"truth":y,"group":a["seed"]//10000,"episode":a["seed"]})
    assert count==432 and len(rows)==432
    return f,rows,{"verified_parent_heads":count,"replayed_parent_episodes":108,"backbone_transfer":False}
def propose(c,models,kind,threshold):
    if not c["options"]:return c["base"],None,0.
    vals=[]
    for o in c["options"]:
        if kind=="confidence":p=.5+(o["alt_conf"]-o["base_conf"])/2
        elif kind=="agreement":p=o["support_alt"]
        else:p=prob(models[kind],o["features"])
        vals.append((p,o))
    p,o=max(vals,key=lambda x:x[0])
    if p<=threshold:return c["base"],None,p
    return o["answer"],o["mode"],p
def evaluate(rows,models,rule):
    gains=loss=changes=opp=0;correct=0
    for c in rows:
        y,mode,p=propose(c,models,rule["kind"],rule["threshold"])
        base=c["base"];t=c["truth"];correct+=y==t
        gains+=int(y==t and base!=t);loss+=int(y!=t and base==t)
        changes+=y!=base;opp+=bool(c["options"] and base!=t)
    return {"n":len(rows),"correct":correct,"gains":gains,"losses":loss,"changes":changes,"opportunities":opp,"objective":(gains-2*loss)/len(rows)}
def train():
    mods=old.native("native");f,rows,ret=history(mods)
    tr=[c for c in rows if c["group"]==947];va=[c for c in rows if c["group"]==983];cal=[c for c in rows if c["group"]==1013]
    assert len(tr)==len(va)==len(cal)==144
    data=[{"x":o["features"],"y":int(o["answer"]==c["truth"]),"weight":1/len(c["options"])} for c in tr for o in c["options"]]
    assert data and len({r["y"] for r in data})==2
    models={k:fit(data,k) for k in ("linear","mlp")}
    ranked=[]
    for k in ("agreement","confidence","linear","mlp"):
        for t in (.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,1.0):
            rule={"kind":k,"threshold":t};ranked.append({"rule":rule,"metrics":evaluate(va,models,rule)})
    # Penalize loss but do not select only by forecast MAE. Zero action is permitted.
    selected=max(ranked,key=lambda x:(x["metrics"]["objective"],x["metrics"]["gains"],-x["metrics"]["losses"]))["rule"]
    vm=evaluate(va,models,selected);cm=evaluate(cal,models,selected)
    admitted=vm["objective"]>0 and cm["objective"]>0 and cm["losses"]<=1
    # Fix controls before fresh exam, including unguarded policy.
    controls={k:max((x for x in ranked if x["rule"]["kind"]==k),key=lambda x:(x["metrics"]["objective"],x["metrics"]["gains"]))["rule"] for k in ("agreement","confidence","linear","mlp")}
    modelsha=dump("router_weights.json",models);dump("historical_cases.json",rows);dump("rule_search.json",ranked)
    fr={"run":os.getenv("GITHUB_RUN_ID"),"parent33":PARENT,"parent_manifest":MANIFEST,"retention":ret,"reg":f["regularization"],"model_sha":modelsha,"split":{"fit":144,"select":144,"calibrate":144},"fit_option_rows":len(data),"fit_disagreement_cases":sum(bool(c["options"]) for c in tr),"selected":selected,"selection":vm,"calibration":cm,"admitted":admitted,"controls":controls,"seeds":SEEDS,"families":FAMILIES,"cost_proxy":old.COST,"fundamentum_source":"Hawkar-usls/Janus-Fundamentum@10a0597944d79d9989c55ee11b1f30d6c213149e","input_contract":"alternative heads conditioned only on acquired pair observations, no hidden query bits or labels"}
    dump("freeze.json",fr);print(json.dumps(fr,sort_keys=True))
def route(c,models,f):
    out={"pair":[c["base"],None,0.]}
    for k,rule in f["controls"].items():out[k]=list(propose(c,models,rule["kind"],rule["threshold"]))
    raw=list(propose(c,models,f["selected"]["kind"],f["selected"]["threshold"]))
    out["shadow"]=raw;out["selected"]=raw if f["admitted"] else out["pair"]
    return out
def forecast():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID")
    models,_=read("frozen","router_weights.json",f["model_sha"]);mods=old.native("frozen/native")
    # E94 geometric certificate uses native functions. It never supplies query labels to router.
    states=fundamentum(mods);e=mods[1]
    cert={"states":len(states),"reversible_switches":len(states)-1,"preserved_target6":all(e.preserves_target6(s) for s in states),"all_raw7":all(e.raw_family(s)==e.RAW7 for s in states),"canonical_hashes":[sha(old.canon(e.canonical(s))) for s in states],"scope":"bounded star, not complete E94 component"}
    certsha=dump("fundamentum_certificate.json",cert);manifest=[]
    for seed in SEEDS:
        for fi,family in enumerate(FAMILIES):
            for i in range(4):
                s=seed*10000+fi*100+i;sp,qp,oracle,_=episode(family,s,mods)
                support,est,heads,pred=prev.prepare(sp,qp,oracle,f["reg"],s)
                row={"seed":s,"family":family,"support":support,"query":qp,"estimates":est,"heads":heads,"predictions":pred}
                row["cases"]=case_features(row);row["routes"]=[route(c,models,f) for c in row["cases"]]
                rh=dump(f"forecast_{s}.json",row);manifest.append({"seed":s,"family":family,"sha256":rh})
    ph=dump("forecast_manifest.json",{"run":f["run"],"freeze_sha256":h,"fundamentum_sha256":certsha,"forecasts":manifest,"query_labels_evaluated":False})
    print(json.dumps({"count":len(manifest),"manifest_sha256":ph,"fundamentum":cert}))
def exam():
    f,h=read("frozen","freeze.json");m,mh=read("predictions","forecast_manifest.json")
    assert m["run"]==f["run"]==os.getenv("GITHUB_RUN_ID") and m["freeze_sha256"]==h and not m["query_labels_evaluated"]
    cert,_=read("predictions","fundamentum_certificate.json",m["fundamentum_sha256"])
    models,_=read("frozen","router_weights.json",f["model_sha"]);mods=old.native("frozen/native");states=fundamentum(mods)
    assert cert["canonical_hashes"]==[sha(old.canon(mods[1].canonical(s))) for s in states]
    rows=[]
    for a in m["forecasts"]:
        row,rh=read("predictions",f"forecast_{a['seed']}.json",a["sha256"])
        sp,qp,oracle,_=episode(a["family"],a["seed"],mods)
        assert [list(v) for v in qp]==row["query"] and [[list(v),oracle(v)] for v in sp]==row["support"]
        assert case_features(row)==row["cases"]
        assert [route(c,models,f) for c in row["cases"]]==row["routes"]
        # Exhaustive invariance of routing features to any unobserved bits.
        for i,c in enumerate(row["cases"]):
            for v in old.POINTS:
                if all(v[j]==c["v"][j] for j in c["asked"]):
                    cp=dict(row);ps=[dict(p) for p in row["predictions"]["pair"]];ps[i]["v"]=list(v)
                    cp["predictions"]=dict(row["predictions"]);cp["predictions"]["pair"]=ps
                    alt=case_features(cp)[i]
                    assert {k:w for k,w in alt.items() if k!="v"}=={k:w for k,w in c.items() if k!="v"}
        ys=[oracle(v) for v in qp]
        for c,rr,y in zip(row["cases"],row["routes"],ys):
            rows.append({"seed":a["seed"],"family":a["family"],"truth":y,"base":c["base"],"asked":c["asked"],"options":len(c["options"]),"routes":rr,"forecast_sha256":rh})
    def summarize(rs):
        n=len(rs);q=sum(len(r["asked"]) for r in rs);opp=sum(r["base"]!=r["truth"] and r["options"]>0 for r in rs)
        return {k:{"accuracy":sum(r["routes"][k][0]==r["truth"] for r in rs)/n,"utility":(sum(r["routes"][k][0]==r["truth"] for r in rs)-old.COST*q)/n,"queries":q,"corrected":sum(r["base"]!=r["truth"] and r["routes"][k][0]==r["truth"] for r in rs),"lost":sum(r["base"]==r["truth"] and r["routes"][k][0]!=r["truth"] for r in rs),"changes":sum(r["routes"][k][0]!=r["base"] for r in rs),"opportunities":opp} for k in MODES}
    agg=summarize(rows);groups={k:summarize([r for r in rows if r["family"]==k]) for k in FAMILIES}
    report={"status":"COUNTERFACTUAL_LOCAL_ROUTING__SCIENTIFIC_HOLD","freeze_sha256":h,"forecast_manifest_sha256":mh,"episodes":len(m["forecasts"]),"test_points":len(rows),"aggregate":agg,"families":groups,"fundamentum":cert,"retention":f["retention"],"predictor_admitted":f["admitted"],"selected_rule":f["selected"],"family_no_regression":all(g["selected"]["utility"]>=g["pair"]["utility"]-1e-12 for g in groups.values()),"selected_no_loss":agg["selected"]["lost"]==0,"promoted":False,"GS_delta_awarded":0,"limitations":["controlled generated binary tasks; E94 structural feasibility original code, seven states of same invariant component, not independent mathematical families","local router reuses pair observations; extra inference cost not charged, no new acquisition","binary disagreements imply all opposite predictions have same answer; models only differ in confidence/features","selection and calibration each only 36 episodes; historical correlations","no live organ federation or EGO/SNAP independent certification","original E94 geometry is a bounded verification and exam source, not a live AGAPE-FUNDAMENTUM bridge"],"results":rows}
    dump("result.json",report);print(json.dumps({k:v for k,v in report.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":train,"forecast":forecast,"test":exam}[sys.argv[1]]()
