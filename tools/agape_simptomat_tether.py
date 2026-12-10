"""Direct AGAPE–Simptomat read-only TETHER. Shared versioned public source bundle.
No execution of downloaded payloads, personal/clinical data, provider calls or writes to peer.
"""
import base64,hashlib,json,os,re,urllib.request
from pathlib import Path
PAIR={"Hawkar-usls/Janus-AGAPE","Hawkar-usls/Simptomat"}
OUT=Path("tether-pair-evidence")
CACHE=Path(".tether-pair-cache")
LINK=".janus/AGAPE_SIMPTOMAT_TETHER.json"
def sha(b):return hashlib.sha256(b).hexdigest()
def get(repo,path,ref):
    if repo not in PAIR or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}|main",ref):raise ValueError("SCOPE")
    url=f"https://api.github.com/repos/{repo}/contents/{path}?ref={ref}"
    token=os.environ.get("GH_TOKEN")
    if not token or any(c in token for c in "\r\n"):raise ValueError("KEY_READ_CREDENTIAL_UNAVAILABLE")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*",path) or any(part in (".","..") for part in path.split("/")):raise ValueError("PATH_SCOPE")
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    req=urllib.request.Request(url,headers={"User-Agent":"JANUS-TETHER-pair-v1","Accept":"application/vnd.github+json","Authorization":"Bearer "+token})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=30) as r: raw=r.read(2000001)
    if len(raw)>2000000:raise ValueError("API_SIZE")
    j=json.loads(raw); b=base64.b64decode(j["content"])
    verify(b,j["sha"]);return b,j["sha"]
def verify(b,blob):
    if len(blob) not in (40,64):raise ValueError("SHA")
    h=hashlib.sha1 if len(blob)==40 else hashlib.sha256
    if h(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=blob:raise ValueError("BLOB")
def main():
    OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    repo=os.environ["GITHUB_REPOSITORY"];assert repo in PAIR
    raw=Path(LINK).read_bytes();m=json.loads(raw)
    assert m["schema"]=="janus.tether.direct.shared_cache.v1" and set(m["members"])==PAIR
    assert all(x is False for x in m["authority"].values())
    peer=next(x for x in PAIR if x!=repo)
    try:
        peerraw,peerblob=get(peer,LINK,"main")
        if raw!=peerraw:raise ValueError("PEER_GENERATION_MISMATCH")
        entries=[]
        for e in m["cache"]["entries"]:
            name=e["name"];assert re.fullmatch(r"[a-z0-9-]+\.py",name)
            p=CACHE/name
            if p.is_symlink():raise ValueError("SYMLINK")
            restored=False
            if p.is_file():
                try:verify(p.read_bytes(),e["blob"]);restored=True
                except ValueError:pass
            if not restored:
                b,blob=get("Hawkar-usls/"+e["repo"],e["path"],e["ref"])
                if blob!=e["blob"]:raise ValueError("PIN")
                p.write_bytes(b)
            b=p.read_bytes();verify(b,e["blob"])
            entries.append({"name":name,"sha256":sha(b),"bytes":len(b),"local_hit":restored})
        assert sum(e["bytes"] for e in entries)<=m["cache"]["max_bytes"]
        if set(p.name for p in CACHE.iterdir())!={e["name"] for e in entries}:raise ValueError("CACHE_LAYOUT")
        fingerprint=sha(json.dumps([{k:v for k,v in e.items() if k!="local_hit"} for e in entries],sort_keys=True,separators=(",",":")).encode())
        report={"status":"PAIR_REPLICA_VERIFIED","repo":repo,"peer":peer,"peer_link_blob":peerblob,"manifest_sha256":sha(raw),"payload_sha256":fingerprint,"entries":entries,"run_id":os.getenv("GITHUB_RUN_ID"),"external_actions":0,"GS_delta_awarded":0}
    except Exception as e:
        report={"status":"HOLD","repo":repo,"peer":peer,"reason":type(e).__name__,"manifest_sha256":sha(raw),"external_actions":0,"GS_delta_awarded":0}
        (OUT/"result.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);raise
    (OUT/"result.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
