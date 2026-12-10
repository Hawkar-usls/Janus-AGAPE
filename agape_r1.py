"""Research-only neural pilot; no action execution or authority."""
import hashlib
import json
import math
import os
import random
import re
import urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/Hawkar-usls/Janus_Genesis/31bded763f761bcd2171cce16c991b3997833f84/chronicles/FIRST_COMPANION_SECOND_LIFE_V18.json"
BLOB = "5ec9c4443b6e164d4caf7f235a508d8c1c782869"
D, H = 128, 12

def digest(b):
    return hashlib.sha256(b).hexdigest()

def features(s):
    s = re.sub(r"@\w+", "@agent", s.lower())
    v = [0.] * D
    for n in (2, 3, 4):
        for i in range(len(s)-n+1):
            h = hashlib.sha256(s[i:i+n].encode()).digest()
            v[int.from_bytes(h[:4], "big") % D] += 1 if h[4] % 2 else -1
    norm = math.sqrt(sum(t*t for t in v)) or 1
    return [t/norm for t in v]

def init(seed):
    r = random.Random(seed)
    return {"w":[[r.uniform(-.15,.15) for _ in range(D)] for _ in range(H)],
            "b":[0.]*H, "o":[r.uniform(-.15,.15) for _ in range(H)], "c":0.}

def forward(m,x):
    h = [math.tanh(sum(a*b for a,b in zip(w,x))+b0) for w,b0 in zip(m["w"],m["b"])]
    z = sum(a*b for a,b in zip(m["o"],h))+m["c"]
    return h, 1/(1+math.exp(-max(-60,min(60,z))))

def update(m,x,y,lr):
    h,p = forward(m,x)
    e = p-y
    grad = [e*a*(1-b*b) for a,b in zip(m["o"],h)]
    for i in range(H):
        m["o"][i] -= lr*e*h[i]
        m["b"][i] -= lr*grad[i]
        for j in range(D):
            m["w"][i][j] -= lr*grad[i]*x[j]
    m["c"] -= lr*e

def score(m,rows):
    predictions = [forward(m,x)[1] for _,x,y in rows]
    return {"n":len(rows),"correct":sum((p>=.5)==bool(y) for p,(_,x,y) in zip(predictions,rows)),
            "log_loss":sum(-y*math.log(max(p,1e-12))-(1-y)*math.log(max(1-p,1e-12)) for p,(_,x,y) in zip(predictions,rows))/len(rows),
            "predictions":[{"step":s,"label":y,"p_positive":p} for p,(s,x,y) in zip(predictions,rows)]}

def main():
    raw = urllib.request.urlopen(SOURCE,timeout=30).read()
    blob = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob != BLOB: raise RuntimeError("source blob mismatch")
    events = json.loads(raw)["life_events"]
    labels = {"GOOD_REALIZED":1,"POWER_MANIFESTED":1,"POWER_SILENT":0,"HARM_REALIZED":0}
    # Predeclared event-level holdout. Same chronicle; NOT independent.
    holdout = {13,15,17,28}
    rows = [(e["step"],features(e["action"]),labels[e["status"]]) for e in events if e["status"] in labels]
    train = [r for r in rows if r[0] not in holdout]
    test = [r for r in rows if r[0] in holdout]
    assert len(test)==4 and len({y for _,_,y in train})==2 and len({y for _,_,y in test})==2
    out = Path("evidence"); out.mkdir(exist_ok=True)
    results=[]
    for seed in (11,23,37):
        m=init(seed)
        before=json.dumps(m,sort_keys=True).encode()
        pre=score(m,test)
        r=random.Random(seed)
        for epoch in range(120):
            batch=train[:]; r.shuffle(batch)
            for _,x,y in batch: update(m,x,y,.04)
        after=json.dumps(m,sort_keys=True).encode()
        assert before!=after
        (out/f"weights_before_{seed}.json").write_bytes(before)
        (out/f"weights_after_{seed}.json").write_bytes(after)
        results.append({"seed":seed,"before":pre,"after":score(m,test),"train_after":score(m,train),"before_sha256":digest(before),"after_sha256":digest(after)})
    majority=int(sum(y for _,_,y in train)*2>=len(train))
    report={"status":"PILOT_ONLY__SCIENTIFIC_HOLD","source":SOURCE,"source_sha256":digest(raw),"source_git_blob":blob,
            "git_sha":os.getenv("GITHUB_SHA"),"run_id":os.getenv("GITHUB_RUN_ID"),"train_steps":[s for s,_,_ in train],
            "holdout_steps":[s for s,_,_ in test],"majority_correct":sum(y==majority for _,_,y in test),
            "results":results,"GS":None,"GS_delta_awarded":0,"independent_holdout":False,"live_integration":False,
            "limitations":["single simulation chronicle","tiny imbalanced sample","event-level holdout is not independent","labels reflect simulation outcomes, not human preferences","no independent safety or retention exam"]}
    (out/"result.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
