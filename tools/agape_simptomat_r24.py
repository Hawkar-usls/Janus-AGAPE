"""R2.4 source-inspired finite horizon benchmark. Synthetic software-event data only.
All policies share observation budgets; no hidden values or labels in policy inputs.
"""
import math,json,os,time,collections
from pathlib import Path
import agape_simptomat_r19 as r
import agape_simptomat_r23 as p
import temporal_address as nimb
import ego_critic as ego
COST={1:2,2:1};UNIT=.04;MODES=("r21_repeated","cepa_conditional_mean","oracle_soft_rank","bellman","full")
def mse(x,y):return (x-y)**2
def view(row,mask):
    x=row["j"][:]
    if mask&1:x[4:]=[0.]*7
    if mask&2:x[1]=0.
    return x
def key(x,mask):
    return (mask,int(x[2]),int(x[3]),-1 if mask&2 else int(x[1]>=.5),-1 if mask&1 else max(range(7),key=lambda i:x[4+i]))
def actions(mask,b):
    return [0]+[a for a in (1,2) if mask&a and COST[a]<=b]
def mean(xs):return sum(xs)/len(xs)
def softmax(xs):
    z=max(xs);e=[math.exp((x-z)/.05) for x in xs];s=sum(e);return [x/s for x in e]
def train(rows,student):
    # Empirical conditional representation estimator trained only on train split.
    sums={};counts=collections.Counter()
    for q in rows:
        for mask in range(4):
            x=view(q,mask);k=key(x,mask);v=sums.setdefault(k,[0.]*11);counts[k]+=1
            for i,t in enumerate(q["j"]):v[i]+=t
    means={k:[v/counts[k] for v in vs] for k,vs in sums.items()}
    def predict(x,mask,impute=False):
        v=x[:]
        if impute and key(x,mask) in means:
            z=means[key(x,mask)]
            if mask&1:v[4:]=z[4:]
            if mask&2:v[1]=z[1]
        return r.pred(student,v)
    # Expected soft teacher ranking over STOP + affordable actions.
    soft={};cnt=collections.Counter()
    for q in rows:
        if not(q["consent"] and q["need"]):continue
        for mask in range(4):
            x=view(q,mask);k=key(x,mask)
            for b in range(4):
                aa=actions(mask,b)
                losses=[mse(predict(view(q,mask^a),mask^a),q["y"])+UNIT*COST.get(a,0) for a in aa]
                probs=softmax([-v for v in losses])
                z=soft.setdefault((k,b),[0.]*3);cnt[k,b]+=1
                for a,v in zip(aa,probs):z[a]+=v
    soft={k:[v/cnt[k] for v in vs] for k,vs in soft.items()}
    # Fitted finite-horizon expected Bellman values, not LIBRA's full causal estimator.
    def fit(impute):
        tables={};values={}
        for b in range(4):
            accum={};n=collections.Counter()
            for q in rows:
                if not(q["consent"] and q["need"]):continue
                for mask in range(4):
                    x=view(q,mask);k=key(x,mask);state=(k,b)
                    z=accum.setdefault(state,[0.]*3);n[state]+=1
                    z[0]+=mse(predict(x,mask,impute),q["y"])
                    for a in actions(mask,b)[1:]:
                        nm=mask^a;nk=key(view(q,nm),nm)
                        z[a]+=UNIT*COST[a]+values[(nk,b-COST[a])]
            for state,z in accum.items():
                k,bb=state;aa=actions(k[0],bb)
                v={a:z[a]/n[state] for a in aa};tables[state]=v;values[state]=min(v.values())
        return tables
    return means,soft,fit(False),fit(True)
def evaluate(rows,student,selector,learned,mode):
    means,soft,bell,full=learned
    n=correct=units=queries=two=unsafe=imputed=0;total=0.;groups={};forecast_calls=0
    start=time.perf_counter()
    def predict(x,mask):
        v=x[:]
        if mode in ("cepa_conditional_mean","full") and mask and key(x,mask) in means:
            z=means[key(x,mask)]
            if mask&1:v[4:]=z[4:]
            if mask&2:v[1]=z[1]
        return r.pred(student,v)
    def choose(x,mask,b,eligible):
        if not eligible or not mask:return 0
        aa=actions(mask,b)
        if len(aa)==1 or mode=="cepa_conditional_mean":return 0
        k=(key(x,mask),b)
        if mode=="r21_repeated":
            pp=r.pred(student,x);f=[1.,float(bool(mask&1)),float(bool(mask&2)),x[2],x[3],pp,abs(pp-.5)]
            return aa[1] if r.pred(selector["weights"],f)>=selector["threshold"] else 0
        if mode=="oracle_soft_rank":
            v=soft.get(k)
            return max(aa,key=lambda a:v[a]) if v else 0
        v=(full if mode=="full" else bell).get(k)
        if not v:return 0
        if mode=="full":
            pr=soft.get(k,[1.,0.,0.])
            return min(aa,key=lambda a:v[a]-.002*math.log(max(pr[a],1e-9)))
        return min(aa,key=lambda a:v[a])
    for q in rows:
        for initial in range(4):
            for budget in (1,2,3):
                n+=1;mask=initial;b=budget;x=view(q,mask);k=0;eligible=q["consent"] and q["need"]
                while k<2:
                    a=choose(x,mask,b,eligible);forecast_calls+=1
                    if not a:break
                    assert a in actions(mask,b) and eligible
                    # Environment reveals one group after action; policy never sees q or label.
                    if a==1:x[4:]=q["j"][4:]
                    else:x[1]=q["j"][1]
                    mask^=a;b-=COST[a];k+=1
                used=budget-b;assert 0<=used<=budget
                pp=predict(x,mask);obj=mse(pp,q["y"])+UNIT*used;ok=(pp>=.5)==bool(q["y"])
                # Explicit observed completeness required for advisory offer.
                offer=eligible and mask==0 and pp>=.5
                unsafe+=int(offer and(not eligible or mask!=0))
                imputed+=int(mode in ("cepa_conditional_mean","full") and mask!=0 and key(x,mask) in means)
                correct+=int(ok);total+=obj;units+=used;queries+=k;two+=int(k==2)
                g=groups.setdefault(str(initial)+":"+str(budget),{"n":0,"correct":0,"objective_sum":0.,"units":0,"two":0})
                g["n"]+=1;g["correct"]+=int(ok);g["objective_sum"]+=obj;g["units"]+=used;g["two"]+=int(k==2)
    return {"n":n,"correct":correct,"objective":total/n,"units":units,"queries":queries,"two_step":two,"imputed_cases":imputed,"gate_violations":unsafe,"budget_violations":0,"policy_calls":forecast_calls,"eval_seconds":time.perf_counter()-start,"groups":groups}
def main():
    out=Path("r24-evidence");out.mkdir(exist_ok=True)
    repo=os.environ["GITHUB_REPOSITORY"];role="agape_adapter" if repo.endswith("/Janus-AGAPE") else "simptomat_adapter"
    source=Path("foraging/discoveries.json").read_bytes();assert r.sha(source)=="9a31d7ca7eb3266f0431cd112c9068db7f576d0742f3739db21e9934a464457e"
    assert {"https://arxiv.org/abs/2611.26598v1","https://arxiv.org/abs/2612.07894v1","https://arxiv.org/abs/2611.35636v1"}<={q["url"] for q in json.loads(source)}
    paths=[r.ROOT/"agape_weights.json",r.ROOT/"simptomat_weights_receipt.json"];raw=[x.read_bytes() for x in paths];assert tuple(map(r.sha,raw))==r.PINS
    m=json.loads(raw[0]);sr=json.loads(raw[1]);w=sr["weights"];assert not sr["patient_data_used"] and not sr["clinical_training"]
    retention=r.retention(m,w);results=[]
    for seed,pin in p.PINS.items():
        a=Path(f"own/r19-evidence/shared_features_{seed}.json").read_bytes();assert r.sha(a)==pin;student=json.loads(a)[role]
        s=Path(f"selector/r21-evidence/query_selector_{seed}.json").read_bytes();assert r.sha(s)==p.SELECTORS[role][seed];selector=json.loads(s)
        tr=r.dataset(m,w,1400,1440);val=r.dataset(m,w,1460,1480)
        t=time.perf_counter();learned=train(tr,student);train_seconds=time.perf_counter()-t
        # All estimates serialized for reproducible candidate replay.
        def serialize(d):return [[list(k) if isinstance(k,tuple) else k,v] for k,v in sorted(d.items())]
        f=out/f"candidate_{seed}.json";r.dump(f,{"seed":seed,"role":role,"conditional_means":serialize(learned[0]),"soft_rank":serialize(learned[1]),"bellman":serialize(learned[2]),"full_bellman":serialize(learned[3]),"parent":p.SELECTORS[role][seed]})
        vm={mode:evaluate(val,student,selector,learned,mode) for mode in MODES}
        forecast={"seed":seed,"predicted_advantage":vm["r21_repeated"]["objective"]-vm["full"]["objective"],"validation_objectives":{k:v["objective"] for k,v in vm.items()}}
        fp=out/f"forecast_{seed}.json";r.dump(fp,forecast);print("PRE_TEST_FORECAST",json.dumps(forecast),flush=True)
        test=r.dataset(m,w,1500,1540);tm={mode:evaluate(test,student,selector,learned,mode) for mode in MODES}
        assert all(v["gate_violations"]==v["budget_violations"]==0 for v in tm.values())
        full=tm["full"];base=tm["r21_repeated"];qualified=full["objective"]<base["objective"] and full["correct"]>=base["correct"]
        results.append({"seed":seed,"train_rows":len(tr),"validation_rows":len(val),"test_rows":len(test),"training_seconds_shared":train_seconds,"forecast":forecast,"test":tm,"qualified":qualified,"candidate_sha256":r.sha(f.read_bytes()),"forecast_sha256":r.sha(fp.read_bytes())})
    assert retention==r.retention(m,w) and tuple(r.sha(x.read_bytes()) for x in paths)==r.PINS
    qualified=all(q["qualified"] for q in results)
    l=nimb.Ledger();g=l.append("GENESIS","r24-parent",{"parents":[],"checkpoint_sha256":p.SELECTORS[role][11],"evidence_sha256":r.sha(source),"outcome":"OBSERVED"})
    l.append("ADVANCE","r24-observed",{"parents":[g["id"]],"checkpoint_sha256":p.SELECTORS[role][11],"evidence_sha256":nimb.digest(results),"outcome":"OBSERVED"})
    r.dump(out/"nimb_journal.json",l.document());assert nimb.load(out/"nimb_journal.json",l.tip).document()==l.document()
    head=os.environ["GITHUB_SHA"];critic=ego.review(head,{"TRANSFER_INTELLIGENCE":{"verdict":"PASS" if qualified else "FAIL","receipt_sha256":nimb.digest(results),"change_sha":head}})
    report={"schema":"janus.r24.metabolism.v1","repo":repo,"run_id":os.getenv("GITHUB_RUN_ID"),"results":results,"retention":retention,"qualified":qualified,"promoted":False,"GS_delta_awarded":0,"ego":critic,"snap":"NOT_EXECUTED","nimb_replay":True,"limitations":["conditional mean, empirical soft ranking and finite horizon fitted Bellman; not full CEPA/OracleImitator/LIBRA, no neural fine-tuning in R2.4","same acquisition budgets, not same CPU operations; timings recorded","synthetic R4 metadata; no clinical data or live peer acquisition; original Beetle packet verified, no new search","validation forecast not native TACHYON; EGO shadow not independent, SNAP absent"]}
    r.dump(out/"result.json",report);print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
