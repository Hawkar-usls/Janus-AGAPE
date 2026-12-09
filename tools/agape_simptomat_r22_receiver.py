"""Read-only addressed BEETLE receipt and bounded source identity checks.
No claims of empirical verification, no unverified gradients.
"""
import hashlib,json,os,re,urllib.request,html,sys
from html.parser import HTMLParser
from pathlib import Path
P=Path
PIN="9a31d7ca7eb3266f0431cd112c9068db7f576d0742f3739db21e9934a464457e"
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,ensure_ascii=False)+"\n")
class Meta(HTMLParser):
    def __init__(self):super().__init__();self.title=None
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if tag=="meta" and d.get("name","").lower()=="citation_title":self.title=d.get("content")
def norm(s):return " ".join(html.unescape(s or "").split()).casefold()
def main():
    out=P("r22-receiver-evidence");out.mkdir(exist_ok=True)
    root=P("incoming");report=json.loads((root/"result.json").read_bytes())
    raw=(root/"discoveries.json").read_bytes();assert sha(raw)==report["candidate_sha256"]==PIN and report["run_id"]=="48417080828"
    rows=json.loads(raw);assert len(rows)==report["candidate_count"] and len(rows)<=24
    cfg=json.loads((root/"effective_directions.json").read_bytes())
    repo=os.environ["GITHUB_REPOSITORY"];assert repo in ("Hawkar-usls/Janus-AGAPE","Hawkar-usls/Simptomat")
    requests=[q for q in report["requests"] if q["target_repository"]==repo];assert len(requests)==2
    lanes={q["id"] for q in cfg["directions"] if repo in q["target_repositories"]}
    assert lanes
    candidates=[q for q in rows if q["direction_id"] in lanes]
    assert len({q["candidate_id"] for q in candidates})==len(candidates)
    checks=[]
    # Independently retrieve at most four landing pages. Identity is not truth.
    for q in sorted(candidates,key=lambda x:(-x["score"],x["candidate_id"]))[:4]:
        assert q["epistemic_status"]=="DISCOVERY_CANDIDATE__NOT_VERIFIED__NO_PROOF_AUTHORITY"
        match=re.fullmatch(r"https://arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)",q["url"])
        check={"candidate_id":q["candidate_id"],"title":q["title"],"url":q["url"],"source_identity":"UNKNOWN","training_admitted":False}
        if match:
            try:
                req=urllib.request.Request("https://arxiv.org/abs/"+match.group(1),headers={"User-Agent":"JANUS-R22-source-identity/1"})
                with urllib.request.urlopen(req,timeout=15) as response:
                    assert response.geturl().startswith("https://arxiv.org/abs/")
                    body=response.read(1000001)
                assert len(body)<=1000000
                parser=Meta();parser.feed(body.decode("utf-8","replace"))
                check["source_identity"]="MATCH" if parser.title and norm(parser.title)==norm(q["title"]) else "MISMATCH_OR_UNKNOWN"
                check["landing_page_sha256"]=sha(body)
            except Exception as e:check["reason"]=type(e).__name__
        checks.append(check)
    result={"schema":"janus.r22.beetle.receiver.v1","repo":repo,"run_id":os.getenv("GITHUB_RUN_ID"),"source_run":48417080828,"source_sha256":PIN,"requests":requests,"addressed_candidates":len(candidates),"source_checks":checks,"identity_matches":sum(c["source_identity"]=="MATCH" for c in checks),"training_admitted":0,"scientific_status":"HOLD","GS_delta_awarded":0,"limitations":["Source identity matches do not validate paper claims or learning benefit","No new neural training; external discoveries remain quarantined","Artifact delivery, not durable global BEETLE inbox or independent SNAP"]}
    dump(out/"result.json",result);print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
