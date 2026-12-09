"""Pinned research-weight cache, no model execution or promotion."""
import hashlib,json,os,pathlib,subprocess,tempfile
P=pathlib.Path
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    raw=P(".janus/AGAPE_SIMPTOMAT_WEIGHT_PAIR.json").read_bytes()
    m=json.loads(raw);assert m["schema"]=="janus.agape.simptomat.weight_pair.v1"
    repo=os.environ["GITHUB_REPOSITORY"];assert repo in m["members"]
    peer=next(x for x in m["members"] if x!=repo)
    # Confirm same version of manifest in the actual peer main branch.
    import base64,urllib.request
    url=f"https://api.github.com/repos/{peer}/contents/.janus/AGAPE_SIMPTOMAT_WEIGHT_PAIR.json?ref=main"
    req=urllib.request.Request(url,headers={"User-Agent":"JANUS-TETHER-weight-v1","Accept":"application/vnd.github+json"})
    j=json.load(urllib.request.urlopen(req,timeout=30))
    assert base64.b64decode(j["content"])==raw,"PEER_GENERATION_MISMATCH"
    root=P(".tether-weight-cache");root.mkdir(exist_ok=True)
    result=[]
    for e in m["payloads"]:
        p=root/e["dest"];assert not p.is_symlink()
        hit=p.is_file() and sha(p.read_bytes())==e["sha256"]
        if not hit:
            with tempfile.TemporaryDirectory() as td:
                subprocess.run(["gh","run","download",str(e["run"]),"--repo",e["repo"],"--name",e["artifact"],"--dir",td],check=True,timeout=90)
                src=P(td)/e["file"];assert src.is_file() and not src.is_symlink() and src.stat().st_size<=m["max_bytes"]
                b=src.read_bytes();assert sha(b)==e["sha256"];p.write_bytes(b)
        b=p.read_bytes();assert sha(b)==e["sha256"]
        data=json.loads(b)
        if e["dest"]=="simptomat_weights_receipt.json":
            assert data["patient_data_used"] is False and data["clinical_training"] is False and data["model_parameters_trained"]==91
            assert len(data["weights"])==7 and all(len(r)==13 for r in data["weights"])
        else:
            assert set(data)=={"w","b","o","c"} and len(data["w"])==12 and all(len(r)==128 for r in data["w"])
        result.append({"file":e["dest"],"sha256":sha(b),"bytes":len(b),"cache_hit":hit})
    assert sum(x["bytes"] for x in result)<=m["max_bytes"]
    assert {p.name for p in root.iterdir()}=={x["file"] for x in result}
    report={"status":"WEIGHT_PAIR_VERIFIED","repo":repo,"peer":peer,"manifest_sha256":sha(raw),"payload_sha256":sha(json.dumps([{k:v for k,v in x.items() if k!="cache_hit"} for x in result],sort_keys=True,separators=(",",":")).encode()),"entries":result,"run_id":os.getenv("GITHUB_RUN_ID"),"promotion":False,"GS_delta_awarded":0}
    out=P("weight-pair-evidence");out.mkdir(exist_ok=True);(out/"result.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
