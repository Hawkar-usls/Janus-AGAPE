"""Read-only iNaiHR candidate intake. No authorization from association."""
import argparse,hashlib,json,os,re,subprocess
from pathlib import Path
from conductor import route,digest,SCHEMA

REPO="Hawkar-usls/iNaiHR"
FEED="janus-synth/state/AGAPE_ASSOCIATIVE_EMPATHY.json"
def need(x,msg):
    if not x:raise ValueError(msg)
def api(path):
    return json.loads(subprocess.check_output(["gh","api","--method","GET",path],timeout=40))
def main():
    import base64
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out={"schema":"janus.agape.inaihr.intake.v1","status":"HOLD","run":os.environ.get("GITHUB_RUN_ID"),"authority_delta":0,"external_effect_permitted":False,"provider_calls":0,"routes":[]}
    try:
        head=api("repos/"+REPO+"/branches/main")["commit"]["sha"]
        need(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}",head) is not None,"INAIHR_REF")
        obj=api("repos/"+REPO+"/contents/"+FEED+"?ref="+head)
        raw=base64.b64decode("".join(obj["content"].split()),validate=True)
        need(obj["encoding"]=="base64" and len(raw)==obj["size"] and len(raw)<250000,"INAIHR_SIZE")
        h=hashlib.sha256 if len(obj["sha"])==64 else hashlib.sha1
        need(h(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()==obj["sha"],"INAIHR_BLOB")
        feed=json.loads(raw)
        need(feed["schema"]=="janus.inaihr.agape.associative_empathy.v1" and digest({k:v for k,v in feed.items() if k!="sha256"})==feed["sha256"],"INAIHR_SEAL")
        need(feed["authority_delta"]==0 and feed["source_mutation"] is False and feed["external_effect_permitted"] is False and feed["provider_calls"]==0,"INAIHR_AUTHORITY")
        need(0<len(feed["routes"])<=12,"INAIHR_ROUTE_COUNT")
        seen=set();rows=[]
        for c in feed["routes"]:
            ident=c["candidate_id"]
            need(re.fullmatch(r"syn:[0-9a-f]{20}",ident) is not None and ident not in seen,"INAIHR_CANDIDATE_ID")
            seen.add(ident)
            need(c["status"]=="CANDIDATE_ONLY" and c["execution_permitted"] is False and c["consent_verified"] is None and c["benefit_evidence_verified"] is None,"INAIHR_CANDIDATE_GATE")
            need(len(c["source_records"])==2 and all(re.fullmatch(r"[0-9a-f]{64}",v["sha256"]) for v in c["source_records"]),"INAIHR_PROVENANCE")
            advisory=route({"schema":SCHEMA,"proposal_id":ident,"consent_verified":None,"harm_reviewed":None,"reversible":None,"benefit_evidence_verified":None,"uncertainty_resolved":None,"affected_parties_reviewed":None,"stop_requested":None})
            need(advisory["phase"]=="STOP" and advisory["execution_permitted"] is False,"AGAPE_UNKNOWN_STOP")
            rows.append({"candidate_id":ident,"topic":c["topic"],"question":c["question"],"source_records":c["source_records"],"advisory":advisory})
        out.update(status="CANDIDATES_RECEIVED_NO_ADMISSION",source_head=head,source_blob=obj["sha"],feed_sha256=feed["sha256"],routes=rows)
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        out["reason"]=type(exc).__name__+":"+str(exc)[:160]
    out["sha256"]=digest(out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,sort_keys=True,ensure_ascii=False,indent=2)+"\n")
    print("AGAPE_INAIHR_INTAKE",out["status"],len(out["routes"]),out["sha256"],flush=True)
if __name__=="__main__":main()
