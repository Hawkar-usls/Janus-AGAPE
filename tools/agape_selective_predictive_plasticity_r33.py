"""R3.3 decision-aware predictive plasticity and exact bounded behavior guard.
Controlled four-bit episodes. No production promotion, native organ or LoRA claim.
"""
import functools,hashlib,itertools,json,math,os,random,time
from pathlib import Path
import agape_relational_homeostasis_r32 as r32
import agape_adaptive_relational_r31 as prev
import agape_emergent_knowledge_r30 as old
OUT=Path("r33-evidence")
PARENT="bbbbaacfaae302201c3ab81fcc56575ad3ffce348d6351d2c23c5d6dc9c71399"
MANIFEST="f73ac371a808c88ab2f5f8a8d1b2b5e8ef0508bce1d8261f7fb5744bd35f2660"
SEEDS=(947,983,1013)
FAMILIES=r32.FAMILIES+("graph_shared_prefix",)
ALTS=r32.ALTS
COST=old.COST
POLICIES=("pair","reactive","decision_aware","certified_switch","certified_tree")
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return sha(p.read_bytes())
def read(root,name,pin=None):return old.read(root,name,pin)
def episode(family,seed,mods):
    if family in r32.FAMILIES:return r32.episode(family,seed,mods)
    rng=random.Random(seed);perm=rng.sample(range(4),4);flips=[rng.randrange(2) for _ in range(4)]
    ids=[str(x) for x in rng.sample(range(1,1000000),6)]
    pts=old.POINTS[:];rng.shuffle(pts)
    def oracle(v):
        bits=[v[perm[i]]^flips[i] for i in range(4)]
        edges=[{"source":ids[i],"target":ids[j]} for bit,(i,j) in zip(bits,((0,1),(1,3),(1,2),(2,3))) if bit]
        return int(mods[2].shortest_path({"nodes":[{"id":v} for v in ids],"edges":edges},ids[0],ids[3],max_edges=3)["found"])
    return pts[:12],pts[12:],oracle,perm
def historical():
    f,h=read("parent32","freeze.json",PARENT);m,mh=read("history32pred","forecast_manifest.json",MANIFEST)
    rep,_=read("history32","result.json")
    assert rep["freeze_sha256"]==h and rep["forecast_manifest_sha256"]==mh and m["freeze_sha256"]==h
    hist,_=read("parent32","historical_rows.json");assert len(hist)==378
    oldmodel,_=read("parent32","risk_model.json",f["model_sha"])
    episodes=[];count=0
    for a in m["forecasts"]:
        q,rh=read("history32pred",f"forecast_{a['seed']}.json",a["sha256"])
        ref=next(x for x in rep["results"] if x["seed"]==a["seed"])
        assert ref["forecast_sha256"]==rh
        for mode,head in q["heads"].items():
            if mode!="majority":assert sha(old.canon(head["weights"]))==head["after_sha"]
            assert json.loads(json.dumps(old.predict(head,[tuple(v) for v in q["query"]])))==q["predictions"][mode]
            count+=1
        assert r32.decide(q,oldmodel,f["bound"])==(q["choices"],q["forecasts"])
        assert ref["choices"]==q["choices"] and ref["forecasts"]==q["forecasts"]
        episodes.append({"seed":a["seed"]//10000,"x":{mode:r32.feature(q["estimates"],q["support"],mode) for mode in ALTS},"y":ref["actual"]})
    assert count==384 and len(episodes)==96
    return f,hist,episodes,{"verified_parent_heads":count,"replayed_policy_forecasts":len(episodes),"backbone_transfer":False}
def rules():
    # Candidates fixed before selection; actual final test outcomes never used.
    return [{"gain":g,"risk":r,"threshold":t,"max_risk":b} for g in ("cv","mean","linear","mlp") for r in ("cv","mean","linear","mlp") for t in (.0,.04,.10) for b in (.10,.20,.35)]
def choice(model,rule,x):
    options={}
    for mode in ALTS:
        v=r32.candidates(model,x[mode],mode)
        options[mode]=[v[rule["gain"]][0],v[rule["risk"]][1]]
    ok=[k for k,(g,r) in options.items() if g>rule["threshold"] and r<=rule["max_risk"]]
    return max(ok,key=lambda k:(options[k][0]-.5*options[k][1],-ALTS.index(k))) if ok else "pair",options
def evaluate_rule(model,rule,episodes):
    gain=loss=0.;switch=safe=opportunities=0
    for e in episodes:
        k,_=choice(model,rule,e["x"])
        opportunities+=int(any(y[0]>1e-9 and y[1]==0 for y in e["y"].values()))
        if k!="pair":
            a,b=e["y"][k];gain+=a;loss+=b;switch+=1;safe+=int(a>1e-9 and b==0)
    n=len(episodes)
    return {"gain":gain/n,"loss":loss/n,"switches":switch,"safe_switches":safe,"opportunities":opportunities,"objective":(gain-2*loss)/n}
def train():
    f,hist,episodes,ret=historical()
    model=r32.fit(hist)
    val=[e for e in episodes if e["seed"] in (811,853)];cal=[e for e in episodes if e["seed"]==907]
    assert len(val)==64 and len(cal)==32
    ranked=[{"rule":r,"metrics":evaluate_rule(model,r,val)} for r in rules()]
    selected=max(ranked,key=lambda x:(x["metrics"]["objective"],x["metrics"]["safe_switches"],-x["metrics"]["loss"]))["rule"]
    # Independent historical calibration checks the selected policy, not selecting anew.
    valm=evaluate_rule(model,selected,val);calm=evaluate_rule(model,selected,cal)
    admitted=valm["objective"]>0 and calm["objective"]>0 and calm["loss"]<=.025
    ms=dump("risk_model.json",model);dump("rule_search.json",ranked)
    freeze={"run":os.getenv("GITHUB_RUN_ID"),"parent32":PARENT,"parent_manifest":MANIFEST,"retention":ret,"regularization":f["regularization"],"model_sha":ms,"fit_rows":len(hist),"selection_episodes":len(val),"calibration_episodes":len(cal),"candidate_rules":len(ranked),"selected_rule":selected,"selection_metrics":valm,"calibration_metrics":calm,"predictor_admitted":admitted,"test_seeds":SEEDS,"families":FAMILIES,"episodes_per_family_seed":4,"query_cost_proxy":COST,"independent_witness":False}
    dump("freeze.json",freeze);print(json.dumps(freeze,sort_keys=True))
def certify(heads):
    # Exhaustive behavior equivalence on the finite four-bit domain. No task labels.
    allpred={k:old.predict(h,old.POINTS) for k,h in heads.items()}
    reference=allpred["pair"];truth={tuple(p["v"]):p["adaptive"] for p in reference}
    baseq={tuple(p["v"]):len(p["asked"]) for p in reference}
    candidates=[]
    for k in ALTS:
        pp=allpred[k]
        equal=all(p["adaptive"]==truth[tuple(p["v"])] for p in pp)
        no_extra=all(len(p["asked"])<=baseq[tuple(p["v"])] for p in pp)
        saved=sum(baseq[tuple(p["v"])]-len(p["asked"]) for p in pp)
        if equal and no_extra and saved>0:candidates.append((saved,k))
    selected=max(candidates)[1] if candidates else "pair"
    # Find a tree implementing exactly the reference's predictions.
    # Restrict branches to never exceed its per-input acquisition count.
    @functools.lru_cache(None)
    def tree(obs):
        vs=[v for v in old.POINTS if all(a is None or a==b for a,b in zip(obs,v))]
        used=sum(x is not None for x in obs)
        if any(used>baseq[v] for v in vs):return None
        outputs={truth[v] for v in vs}
        if len(outputs)==1:return (0,{"y":next(iter(outputs))})
        options=[]
        for i,x in enumerate(obs):
            if x is not None:continue
            nodes=[]
            for b in (0,1):
                nxt=list(obs);nxt[i]=b;nodes.append(tree(tuple(nxt)))
            if all(n is not None for n in nodes):
                options.append((len(vs)+sum(n[0] for n in nodes),i,{"i":i,"children":[n[1] for n in nodes]}))
        if not options:return None
        best=min(options,key=lambda z:(z[0],z[1]));return best[0],best[2]
    t=tree((None,)*4)
    # Original deterministic policy is feasible; assert this rather than silently relax protection.
    assert t is not None
    def run(v):
        node=t[1];asked=[]
        while "i" in node:
            i=node["i"];assert i not in asked
            asked.append(i);node=node["children"][v[i]]
        return node["y"],asked
    for v in old.POINTS:
        y,q=run(v);assert y==truth[v] and len(q)<=baseq[v]
    return selected,t[1],{"domain_cases":16,"behavior_equal":True,"pointwise_query_nonincrease":True,"tree_total_queries":t[0],"pair_total_queries":sum(baseq.values()),"equivalent_switch":selected}
def tree_predictions(pred,tree):
    out=[]
    for p in pred:
        node=tree;asked=[]
        while "i" in node:
            i=node["i"];asked.append(i);node=node["children"][p["v"][i]]
        out.append(p|{"adaptive":node["y"],"asked":asked})
    return out
def prepare(row,model,f):
    x={k:r32.feature(row["estimates"],row["support"],k) for k in ALTS}
    raw,opts=choice(model,f["selected_rule"],x)
    chosen=raw if f["predictor_admitted"] else "pair"
    safe,tree,cert=certify(row["heads"])
    pred=row["predictions"]
    choices={"pair":"pair","reactive":prev.select(row["estimates"],{"name":"cv_plain","penalty":0.,"trend":0.}),"decision_aware":chosen,"certified_switch":safe,"certified_tree":"tree"}
    policies={k:(tree_predictions(pred["pair"],tree) if k=="certified_tree" else pred[m]) for k,m in choices.items()}
    return choices,opts,cert,tree,policies,raw
def forecast():
    f,h=read("frozen","freeze.json");assert f["run"]==os.getenv("GITHUB_RUN_ID")
    model,_=read("frozen","risk_model.json",f["model_sha"]);mods=old.native("frozen/native");manifest=[]
    for seed in SEEDS:
        for fi,family in enumerate(FAMILIES):
            for i in range(4):
                s=seed*10000+fi*100+i;sp,qp,oracle,_=episode(family,s,mods)
                support,est,heads,pred=prev.prepare(sp,qp,oracle,f["regularization"],s)
                row={"seed":s,"family":family,"support":support,"query":qp,"estimates":est,"heads":heads,"predictions":pred}
                row["choices"],row["forecasts"],row["certificate"],row["tree"],row["policies"],row["shadow_choice"]=prepare(row,model,f)
                rh=dump(f"forecast_{s}.json",row);manifest.append({"seed":s,"family":family,"sha256":rh})
    ph=dump("forecast_manifest.json",{"run":f["run"],"freeze_sha256":h,"forecasts":manifest,"query_labels_evaluated":False})
    print(json.dumps({"count":len(manifest),"manifest_sha256":ph}))
def exam():
    f,h=read("frozen","freeze.json");m,mh=read("predictions","forecast_manifest.json")
    assert m["run"]==f["run"]==os.getenv("GITHUB_RUN_ID") and m["freeze_sha256"]==h and not m["query_labels_evaluated"]
    model,_=read("frozen","risk_model.json",f["model_sha"]);mods=old.native("frozen/native");rows=[]
    for a in m["forecasts"]:
        row,rh=read("predictions",f"forecast_{a['seed']}.json",a["sha256"])
        sp,qp,oracle,_=episode(a["family"],a["seed"],mods)
        assert [list(v) for v in qp]==row["query"] and [[list(v),oracle(v)] for v in sp]==row["support"]
        check=prepare(row,model,f)
        assert json.loads(json.dumps(check))==[row[k] for k in ("choices","forecasts","certificate","tree","policies","shadow_choice")]
        ys=[oracle(v) for v in qp];base=row["policies"]["pair"];base_score=old.score(base,ys)
        metrics={}
        for k,pp in row["policies"].items():
            score=old.score(pp,ys)
            lost=sum(b["adaptive"]==y and c["adaptive"]!=y for b,c,y in zip(base,pp,ys))
            if k.startswith("certified"):
                assert lost==0 and all(b["adaptive"]==c["adaptive"] and len(c["asked"])<=len(b["asked"]) for b,c in zip(base,pp))
            metrics[k]=score|{"lost":lost,"changed":int(pp!=base),"positive_safe":int(score["adaptive_utility"]>base_score["adaptive_utility"]+1e-9 and lost==0)}
        shadow=row["predictions"][row["shadow_choice"]];ss=old.score(shadow,ys)
        metrics["shadow_decision"]=ss|{"lost":sum(b["adaptive"]==y and c["adaptive"]!=y for b,c,y in zip(base,shadow,ys)),"changed":int(shadow!=base),"positive_safe":int(ss["adaptive_utility"]>base_score["adaptive_utility"]+1e-9 and all(not(b["adaptive"]==y and c["adaptive"]!=y) for b,c,y in zip(base,shadow,ys)))}
        possible=any(g>1e-9 and l==0 for g,l in (r32.outcome(row["predictions"],ys,k) for k in ALTS))
        rows.append({"family":a["family"],"seed":a["seed"],"forecast_sha256":rh,"metrics":metrics,"certificate":row["certificate"],"safe_opportunity":possible})
    def summary(rs):
        return {k:{"accuracy":sum(r["metrics"][k]["adaptive_correct"] for r in rs)/(4*len(rs)),"utility":sum(r["metrics"][k]["adaptive_utility"] for r in rs)/len(rs),"queries":sum(r["metrics"][k]["queries"] for r in rs),"lost_pair_correct":sum(r["metrics"][k]["lost"] for r in rs),"changed_episodes":sum(r["metrics"][k]["changed"] for r in rs),"positive_safe_episodes":sum(r["metrics"][k]["positive_safe"] for r in rs)} for k in (*POLICIES,"shadow_decision")}
    agg=summary(rows);groups={k:summary([r for r in rows if r["family"]==k]) for k in FAMILIES}
    report={"status":"SELECTIVE_PREDICTIVE_PLASTICITY__SCIENTIFIC_HOLD","freeze_sha256":h,"forecast_manifest_sha256":mh,"episodes":len(rows),"test_points":4*len(rows),"aggregate":agg,"families":groups,"predictor_admitted":f["predictor_admitted"],"safe_alternative_opportunity_episodes":sum(r["safe_opportunity"] for r in rows),"finite_certificate_checks":16*len(rows),"retention":f["retention"],"promoted":False,"GS_delta_awarded":0,"limitations":["generated binary fixtures, original predicates compute outcomes","exact behavioral certificate only preserves reference decisions, not correctness or generalization outside 16 states","tree optimizer is symbolic, not neural plasticity; predictive branch uses separately trained weights","query proxy excludes actual compute and model-selection overhead","decision selection uses correlated historical episodes; calibration is not independent confidence bound","separate runners same repository, no independent EGO/SNAP or AIFC","no live organ federation or backbone transfer"],"results":rows}
    dump("result.json",report);print(json.dumps({k:v for k,v in report.items() if k!="results"},sort_keys=True))
if __name__=="__main__":{"train":train,"forecast":forecast,"test":exam}[__import__("sys").argv[1]]()
