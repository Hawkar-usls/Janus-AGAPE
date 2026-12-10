"""R2.5: neural distillation of R2.4 mechanisms on observed workflow outcomes.
Predictive proxy only: no causal utility, action authority or production promotion.
"""
import collections, hashlib, json, math, os, random, time, urllib.request, urllib.parse
from pathlib import Path
import agape_simptomat_r19 as parent

OUT=Path("r25-evidence")
REPOS=("Hawkar-usls/Janus-AGAPE","Hawkar-usls/Simptomat","Hawkar-usls/Janus-Demiurge","Hawkar-usls/Janus_Genesis","Hawkar-usls/janus-lapis")
CUTOFF="2026-12-10T10:45:00Z"
COST={0:0,1:2,2:1}
UNIT=.04
def dump(name,obj):
    b=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    (OUT/name).write_bytes(b)
    return hashlib.sha256(b).hexdigest()
def get(url):
    req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json","Authorization":"Bearer "+os.environ["GH_TOKEN"],"User-Agent":"JANUS-AGAPE-R25"})
    with urllib.request.urlopen(req,timeout=30) as f:return json.load(f)
def snapshot():
    rows=[]; sources=[]
    for repo in REPOS:
        for page in (1,2,3):
            url="https://api.github.com/repos/"+repo+"/actions/runs?"+urllib.parse.urlencode({"per_page":100,"page":page,"created":"<="+CUTOFF})
            raw=get(url)["workflow_runs"]
            sources.append({"url":url,"count":len(raw)})
            for x in raw:
                if x["status"]!="completed" or x["conclusion"] not in ("success","failure","cancelled","timed_out") or not x.get("updated_at") or x["updated_at"]>CUTOFF:continue
                rows.append({"repo":repo,**{k:x[k] for k in ("id","name","event","head_sha","created_at","updated_at","conclusion","html_url","run_attempt","workflow_id")}})
            if len(raw)<100:break
    unique={(x["repo"],x["id"]):x for x in rows}
    return sorted(unique.values(),key=lambda x:(x["created_at"],x["repo"],x["id"])),sources
def vec(row,history):
    # Only outcomes of earlier runs whose final update predates the target creation.
    prior=[p for p in history if p["repo"]==row["repo"] and p["updated_at"]<row["created_at"] and p["id"]!=row["id"]]
    prior.sort(key=lambda p:p["updated_at"],reverse=True)
    same=[p for p in prior if p["workflow_id"]==row["workflow_id"]][:5]
    recent=prior[:10]
    def frac(xs):return sum(x["conclusion"]=="success" for x in xs)/len(xs) if xs else .5
    # Two independently acquired feature groups; no current-run conclusion or attempt in inputs.
    base=[float(row["repo"]==r) for r in REPOS]+[float(row["event"]==e) for e in ("push","pull_request","schedule","workflow_dispatch")]
    groups=[frac(same),len(same)/5, float(bool(same) and same[0]["conclusion"]=="success"),frac(recent),len(recent)/10,float(bool(recent) and recent[0]["conclusion"]=="success")]
    return {"x":base+groups,"y":int(row["conclusion"]=="success"),"id":row["id"],"repo":row["repo"],"created":row["created_at"],"resolved":row["updated_at"],"head":row["head_sha"]}
def view(q,m):
    x=q["x"][:]
    if m&1:x[9:12]=[0.]*3
    if m&2:x[12:15]=[0.]*3
    return x
def acts(m,b):return [0]+[a for a in (1,2) if m&a and COST[a]<=b]
def key(x,m):
    return (m,tuple(x[:5]),-1 if m&1 else int(x[9]>=.5),-1 if m&2 else int(x[12]>=.5))
def avg(xs):return sum(xs)/len(xs)
def soft(v):
    z=min(v);s=[math.exp(-(a-z)/.05) for a in v];return [a/sum(s) for a in s]
class Teacher:
    def __init__(self,rows):
        self.stats=collections.defaultdict(list)
        for q in rows:
            for m in range(4):
                x=view(q,m)
                for k in (key(x,m),("fallback",m)):
                    self.stats[k].append(q)
        self.values={};self.ranks={}
        for b in range(4):
            for k,qs in self.stats.items():
                m=k[1] if k[0]=="fallback" else k[0]
                aa=acts(m,b);v=[];sr=[0.]*3
                for a in aa:
                    if a==0:v.append(avg([(self.predict(view(q,m),m)-q["y"])**2 for q in qs]))
                    else:v.append(UNIT*COST[a]+avg([min(self.q(view(q,m^a),m^a,b-COST[a])) for q in qs]))
                for q in qs:
                    local=[(self.predict(view(q,m^a),m^a)-q["y"])**2+UNIT*COST[a] for a in aa]
                    for a,p in zip(aa,soft(local)):sr[a]+=p/len(qs)
                self.values[k,b]=v;self.ranks[k,b]=sr
    def k(self,x,m):
        k=key(x,m)
        return k if k in self.stats else ("fallback",m)
    def impute(self,x,m):
        qs=self.stats[self.k(x,m)];return [avg([q["x"][i] for q in qs]) for i in range(9,15)]
    def predict(self,x,m):
        return avg([q["y"] for q in self.stats[self.k(x,m)]])
    def q(self,x,m,b):return self.values[self.k(x,m),b]
    def rank(self,x,m,b):return self.ranks[self.k(x,m),b]
    def choose(self,x,m,b):
        aa=acts(m,b);return min(zip(aa,self.q(x,m,b)),key=lambda av:av[1]-.002*math.log(max(self.rank(x,m,b)[av[0]],1e-9)))[0]
def sig(z):return 1/(1+math.exp(-max(-30,min(30,z))))
class Net:
    # 18 -> 12 -> 13; outputs: probability, imputation(6), Q(3), soft rank(3).
    def __init__(self,seed):
        r=random.Random(seed);self.w=[[r.uniform(-.2,.2) for _ in range(19)] for _ in range(12)]
        self.o=[[r.uniform(-.2,.2) for _ in range(13)] for _ in range(13)]
    def weights(self):return {"w":self.w,"o":self.o}
    def f(self,x,m,b):
        z=x+[float(bool(m&1)),float(bool(m&2)),b/3,1.]
        h=[math.tanh(sum(a*t for a,t in zip(w,z))) for w in self.w]+[1.]
        return z,h,[sig(sum(a*t for a,t in zip(w,h))) for w in self.o]
    def step(self,x,m,b,target,mask,lr=.04):
        z,h,p=self.f(x,m,b)
        e=[(p[i]-target[i])*mask[i] for i in range(13)]
        dh=[(1-h[j]**2)*sum(e[i]*self.o[i][j] for i in range(13)) for j in range(12)]
        for i in range(13):
            for j in range(13):self.o[i][j]-=lr*e[i]*h[j]
        for j in range(12):
            for k in range(19):self.w[j][k]-=lr*dh[j]*z[k]
    def predict(self,x,m,b):
        # Learned conditional representation, then value head; mask remains explicit.
        _,_,p=self.f(x,m,b);v=x[:]
        if m&1:v[9:12]=p[1:4]
        if m&2:v[12:15]=p[4:7]
        return self.f(v,m,b)[2][0]
    def choose(self,x,m,b):
        p=self.f(x,m,b)[2]
        return min(acts(m,b),key=lambda a:p[7+a]-.002*math.log(max(p[10+a],1e-9)))
def fit(net,teacher,rows,seed):
    rng=random.Random(seed);samples=[]
    for q in rows:
        for m in range(4):
            x=view(q,m)
            for b in (1,2,3):
                aa=acts(m,b);v=[0.]*3
                for a,t in zip(aa,teacher.q(x,m,b)):v[a]=min(1.,t)
                target=[.8*q["y"]+.2*teacher.predict(x,m)]+teacher.impute(x,m)+v+teacher.rank(x,m,b)
                mask=[1.]+[.25]*6+[float(a in aa) for a in range(3)]+[.25*float(a in aa) for a in range(3)]
                samples.append((x,m,b,target,mask))
    for _ in range(12):
        rng.shuffle(samples)
        for x,m,b,t,k in samples:net.step(x,m,b,t,k)
    return 12*len(samples)
def evaluate(rows,teacher,net,mode):
    n=correct=units=calls=0;loss=0.;start=time.perf_counter()
    for q in rows:
        for initial in range(4):
            for budget in (1,2,3):
                m=initial;b=budget;x=view(q,m)
                for _ in range(2):
                    aa=acts(m,b);calls+=1
                    if mode=="stop":a=0
                    elif mode=="one_step":
                        rank=teacher.rank(x,m,b);a=max(aa,key=lambda a:rank[a])
                    elif mode=="teacher":a=teacher.choose(x,m,b)
                    else:a=net.choose(x,m,b)
                    assert a in aa
                    if not a:break
                    m^=a;b-=COST[a];x=view(q,m)
                    if mode=="one_step":break
                p=net.predict(x,m,b) if mode=="neural" else teacher.predict(x,m)
                assert 0<=b<=budget and 0<=p<=1
                units+=budget-b;n+=1;correct+=int((p>=.5)==bool(q["y"]));loss+=(p-q["y"])**2+UNIT*(budget-b)
    return {"n":n,"correct":correct,"units":units,"objective":loss/n,"policy_calls":calls,"seconds":time.perf_counter()-start}
def main():
    OUT.mkdir(exist_ok=True)
    raw,sources=snapshot();receipt=dump("observations.json",{"cutoff":CUTOFF,"sources":sources,"records":raw})
    rows=[vec(q,raw) for q in raw]
    # Temporal split, dropping outcomes not yet known at the next period boundary.
    assert len(rows)>=60,"INSUFFICIENT_OBSERVATIONS"
    t1=rows[int(len(rows)*.6)]["created"];t2=rows[int(len(rows)*.8)]["created"]
    tr=[q for q in rows if q["created"]<t1 and q["resolved"]<t1]
    va=[q for q in rows if t1<=q["created"]<t2 and q["resolved"]<t2]
    te=[q for q in rows if q["created"]>=t2]
    assert all(len(x)>=10 and len({q["y"] for q in x})==2 for x in (tr,va,te)),"INSUFFICIENT_TEMPORAL_CLASS_SUPPORT"
    # Original parent weights verified and not altered.
    paths=[parent.ROOT/"agape_weights.json",parent.ROOT/"simptomat_weights_receipt.json"]
    rawweights=[x.read_bytes() for x in paths];assert tuple(map(parent.sha,rawweights))==parent.PINS
    m=json.loads(rawweights[0]);w=json.loads(rawweights[1])["weights"];ret=parent.retention(m,w)
    teacher=Teacher(tr);results=[];forecasts=[]
    for seed in (11,23,37):
        net=Net(seed);before=dump(f"before_{seed}.json",net.weights());start=time.perf_counter()
        updates=fit(net,teacher,tr,seed);elapsed=time.perf_counter()-start
        after=dump(f"after_{seed}.json",net.weights());assert before!=after
        val={k:evaluate(va,teacher,net,k) for k in ("stop","one_step","teacher","neural")}
        forecast={"seed":seed,"validation":val,"predicted_gain":val["teacher"]["objective"]-val["neural"]["objective"],"weights_sha256":after}
        forecasts.append(forecast);dump(f"forecast_{seed}.json",forecast)
        results.append({"seed":seed,"before_sha256":before,"after_sha256":after,"updates":updates,"training_seconds":elapsed,"net":net})
    # All forecasts sealed before test evaluation.
    forecast_sha=dump("forecasts.json",forecasts)
    for r in results:
        net=r.pop("net");r["test"]={k:evaluate(te,teacher,net,k) for k in ("stop","one_step","teacher","neural")}
        a=r["test"]["neural"];b=r["test"]["teacher"]
        r["qualified"]=a["objective"]<b["objective"] and a["correct"]>=b["correct"]
    assert ret==parent.retention(m,w) and tuple(parent.sha(x.read_bytes()) for x in paths)==parent.PINS
    report={"status":"NEURAL_PILOT__SCIENTIFIC_HOLD","run_id":os.getenv("GITHUB_RUN_ID"),"head":os.getenv("GITHUB_SHA"),"observations_sha256":receipt,"forecast_sha256":forecast_sha,"split":{"train":len(tr),"validation":len(va),"test":len(te),"validation_from":t1,"test_from":t2},"results":results,"retention":ret,"qualified":all(r["qualified"] for r in results),"promoted":False,"GS_delta_awarded":0,"limitations":["workflow success is a predictive proxy, not causal knowledge utility or human value","offline replay of observed historical features; no live acquisition or randomized interventions","statistical teacher adapted from R2.4 to real workflow metadata; not directly comparable to old synthetic score","identical acquisition budgets, recorded runtime not equal compute","original parent retention suite uses synthetic controls; no backbone fine-tuning","no independent EGO/SNAP, original TACHYON benefit model, or native AUTODIDACT admission"]}
    dump("result.json",report);print(json.dumps(report,indent=2))
if __name__=="__main__":main()
