"""R2.5A: neural forecasting of real historical BEETLE triage routes.
Read-only replay, no source fetching, no paid calls, no champion promotion.
"""
import argparse, collections, hashlib, json, math, os, random, subprocess, time
from pathlib import Path
from urllib.parse import urlsplit

PIN = "c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
STATUS = "TRIAGED_TO_RESEARCH_CONTEXT_NOT_VERIFIED"
UNKNOWN = "__UNSEEN__"
NONE = "__NO_ROUTE__"
SEEDS = (11, 23, 37)
OUT = Path("r25a-evidence")

def sha(b): return hashlib.sha256(b).hexdigest()
def dump(path, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha(raw)
def read(path):
    b = path.read_bytes()
    return json.loads(b), sha(b)
def load(root):
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip() == PIN
    rt = root / "data/beetle-runtime"
    cursor, _ = read(rt / "PROCESSING_ACK.json")
    assert cursor["last_sequence"] == 108 and cursor["status"] == STATUS
    rows = []
    for f in (rt/"receipts").glob("*.json"):
        a, ah = read(f)
        bid = a["batch_id"]
        assert f.name == bid+".json"
        b, bh = read(rt/"results"/f.name)
        _, ih = read(root/"data/beetle-inbox/batches"/f.name)
        assert a["schema"] == "janus.beetle.processing_receipt.v1"
        assert b["schema"] == "janus.beetle.triage_result.v1"
        assert a["result_sha256"] == bh and a["input_sha256"] == b["input_sha256"] == ih
        assert a["sequence"] == b["sequence"] and a["batch_id"] == b["batch_id"]
        assert a["status"] == b["status"] == STATUS and a["authority_delta"] == 0
        assert a["processor_sha256"] == b["processor_sha256"] == cursor["processor_sha256"]
        assert not b["capabilities"]["is_verified_evidence"]
        rr = b["research_routes"]
        if rr:
            route = rr[0]
            host = urlsplit(route["source_url"]).hostname
            assert host and route["direction_id"]
            label = route["direction_id"] + "|" + host.lower()
        else: label = NONE
        rows.append({"sequence":a["sequence"],"batch_id":bid,"receipt_sha256":ah,
                     "result_sha256":bh,"input_sha256":ih,"class":label})
    rows.sort(key=lambda q:q["sequence"])
    assert [q["sequence"] for q in rows] == list(range(1,109))
    assert rows[-1]["receipt_sha256"] == cursor["receipt_sha256"] and rows[-1]["batch_id"] == cursor["batch_id"]
    return rows

def softmax(z):
    m=max(z); v=[math.exp(a-m) for a in z]; s=sum(v)
    return [a/s for a in v]
def forward(w, x):
    h=[math.tanh(b+sum(row[i]*v for i,v in x)) for row,b in zip(w["trunk"],w["bias"])]
    p=[softmax([b+sum(v*u for v,u in zip(row,h)) for row,b in zip(o,bs)])
       for o,bs in zip(w["heads"],w["head_bias"])]
    return h,p
def init(n,seed):
    r=random.Random(seed)
    return {"trunk":[[r.uniform(-.12,.12) for _ in range(4*n)] for _ in range(16)],
            "bias":[0.]*16,
            "heads":[[[r.uniform(-.12,.12) for _ in range(16)] for _ in range(n)] for _ in range(2)],
            "head_bias":[[0.]*n for _ in range(2)]}
def feature(labels,t,idx):
    n=len(idx); return [(i*n+idx.get(v,idx[UNKNOWN]),1.) for i,v in enumerate(labels[t-4:t])]
def update(w,x,targets,lr=.035):
    h,p=forward(w,x)
    dh=[0.]*16
    for k,y in enumerate(targets):
        dz=[(a-(j==y))*.5 for j,a in enumerate(p[k])]
        for j,e in enumerate(dz):
            for i in range(16):
                dh[i]+=e*w["heads"][k][j][i]
                w["heads"][k][j][i]-=lr*e*h[i]
            w["head_bias"][k][j]-=lr*e
    for i,v in enumerate(h):
        e=dh[i]*(1-v*v)
        for j,a in x: w["trunk"][i][j]-=lr*e*a
        w["bias"][i]-=lr*e
def loss(w,labels,ts,idx):
    return sum(-math.log(max(1e-12,forward(w,feature(labels,t,idx))[1][k][idx.get(labels[t+k],idx[UNKNOWN])]))
               for t in ts for k in (0,1))/(2*len(ts))
def normalize(v):
    s=sum(v); return [a/s for a in v]
def baselines(train,idx):
    n=len(idx); counts=[.01]*n
    for v in train: counts[idx[v]]+=1
    freq=normalize(counts)
    trans=[[.25*v for v in freq] for _ in range(n)]
    for a,b in zip(train,train[1:]): trans[idx[a]][idx[b]]+=1
    return freq,[normalize(row) for row in trans]
def predict_baseline(mode,history,idx,freq,trans):
    if mode=="frequency": return [freq,freq]
    last=idx.get(history[-1],idx[UNKNOWN])
    if mode=="persistence":
        p=[.05*v for v in freq];p[last]+=.95
        return [p,p]
    p=trans[last]
    q=[sum(p[i]*trans[i][j] for i in range(len(p))) for j in range(len(p))]
    return [p,q]
def evaluate(labels,ts,idx,classes,predict,lookahead):
    correct=[0,0]; hits=needs=oov=0; nll=0.; forecasts=[]
    for t in ts:
        p=predict(t)
        scores=[p[0][j]+(p[1][j] if lookahead else 0.) for j in range(len(classes))]
        eligible=[j for j,v in enumerate(classes) if v not in (UNKNOWN,NONE)]
        cache=[classes[j] for j in sorted(eligible,key=lambda j:(-scores[j],classes[j]))[:2]]
        guesses=[classes[max(range(len(classes)),key=lambda j:v[j])] for v in p]
        actual=labels[t:t+2]
        forecasts.append({"origin_sequence":t,"target_sequences":[t+1,t+2],"predictions":guesses,
                          "cache_plan":cache,"actual":actual})
        for k,y in enumerate(actual):
            j=idx.get(y,idx[UNKNOWN]); oov+=int(y not in idx)
            correct[k]+=int(y==guesses[k]); nll-=math.log(max(1e-12,p[k][j]))
            if y!=NONE:
                needs+=1; hits+=int(y in cache)
    assert needs>0
    return {"origins":len(ts),"targets":2*len(ts),"needs":needs,"oov":oov,
            "horizon1_correct":correct[0],"horizon2_correct":correct[1],
            "cache_hits":hits,"cache_hit_rate":hits/needs,"nll":nll/(2*len(ts)),
            "forecasts":forecasts}
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    start=time.perf_counter(); rows=load(a.source); dataset_hash=dump(OUT/"dataset_manifest.json",rows)
    labels=[r["class"] for r in rows]; train=labels[:64]
    classes=sorted(set(train)|{UNKNOWN}); idx={v:i for i,v in enumerate(classes)}
    assert len(set(train)-{NONE})>=2, "INSUFFICIENT_TRAIN_ROUTE_DIVERSITY"
    tr=list(range(4,63)); val=list(range(64,85)); test=list(range(86,107))
    freq,trans=baselines(train,idx); base={}
    for m in ("frequency","persistence","markov"):
        base[m]=evaluate(labels,test,idx,classes,
             lambda t,m=m:predict_baseline(m,labels[t-4:t],idx,freq,trans),True)
    results=[]
    for seed in SEEDS:
        w=init(len(classes),seed); rng=random.Random(seed)
        initial=dump(OUT/f"initial_{seed}.json",w)
        best=None; bestloss=float("inf"); epoch=0
        for e in range(120):
            order=tr[:];rng.shuffle(order)
            for t in order:
                update(w,feature(labels,t,idx),[idx[labels[t]],idx[labels[t+1]]])
            l=loss(w,labels,val,idx)
            if l<bestloss:
                bestloss=l;best=json.loads(json.dumps(w));epoch=e+1
        assert best is not None
        final=dump(OUT/f"trained_{seed}.json",best)
        assert initial!=final
        predict=lambda t:forward(best,feature(labels,t,idx))[1]
        v=evaluate(labels,val,idx,classes,predict,True)
        forecast_hash=dump(OUT/f"pretest_{seed}.json",{"validation":v,"best_epoch":epoch,
                       "validation_nll":bestloss,"weight_sha256":final,"classes":classes})
        print("VALIDATION_FROZEN",seed,forecast_hash,flush=True)
        one=evaluate(labels,test,idx,classes,predict,False)
        two=evaluate(labels,test,idx,classes,predict,True)
        ok=(all(two["cache_hits"]>b["cache_hits"] for b in base.values())
             and two["cache_hits"]>one["cache_hits"]
             and two["horizon1_correct"]>=base["markov"]["horizon1_correct"])
        results.append({"seed":seed,"initial_sha256":initial,"trained_sha256":final,
                        "validation_sha256":forecast_hash,"best_epoch":epoch,
                        "neural_one_step":one,"neural_two_step":two,"qualified":ok})
    report={"schema":"janus.r25a.beetle.route_forecast.v1","repo":os.getenv("GITHUB_REPOSITORY"),
            "run_id":os.getenv("GITHUB_RUN_ID"),"source_commit":PIN,"dataset_sha256":dataset_hash,
            "rows":len(rows),"train_classes":classes,"split":{"train":[1,64],"validation":[65,86],"test":[87,108]},
            "baselines":base,"seeds":results,"qualified":all(r["qualified"] for r in results),
            "promoted":False,"GS_delta_awarded":0,"scientific_status":"HOLD",
            "paid_calls":0,"external_acquisition_calls":0,"seconds":time.perf_counter()-start,
            "limitations":["Real historical triage labels, not verified knowledge demand or usefulness",
            "Two-step cache planning is replay, not live acquisition; no actual resource reservation",
            "Same history in both repos is reproducibility only; not independent SNAP",
            "No modification or functional retention exam of previous weights; original organ integration not certified"]}
    dump(OUT/"result.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("baselines","seeds")}),flush=True)
if __name__=="__main__":main()
