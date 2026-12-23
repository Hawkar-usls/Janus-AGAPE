"""R2 research knowledge intake and exam manifest. No model invocation or gradients."""
import argparse, hashlib, json
from pathlib import Path
SCHEMA="janus.agape.gravity_of_love.temporal_synthesis.r2"
REQUIRED={"time_ontology","mathematical_models","competing_hypotheses","independent_protocol","agape_admission","source_manifest","epistemic_boundaries"}
def evaluate(record):
    a=record.get("agape_admission",{})
    p=record.get("independent_protocol",{})
    b=record.get("epistemic_boundaries",{})
    checks={
      "schema":record.get("schema")==SCHEMA,
      "required_sections":REQUIRED.issubset(record),
      "source_count":len(record.get("source_manifest",[]))>=8,
      "no_physics_claim":bool(b.get("non_claims")) and bool(b.get("metaphor_only")),
      "real_only":p.get("real_data_only") is True and p.get("no_synthetic_evidence") is True,
      "exam_manifest":len(a.get("exam_questions",[]))>=6,
      "no_false_training":a.get("weights_updated") is False and a.get("understanding_proven") is False and a.get("independent_maat") is False,
      "promotion_hold":record.get("promotion_gate",{}).get("G67")=="HOLD",
    }
    return {"schema":"janus.agape.gravity_love.r2.receipt.v1","status":"KNOWLEDGE_CONTRACT_PASS__MODEL_UNTESTED" if all(checks.values()) else "HOLD","checks":checks,"understanding_proven":False,"weights_updated":False,"independent_maat":False,"actual_model_responses":[],"exam_status":"NOT_RUN"}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    raw=args.input.read_bytes()
    report=evaluate(json.loads(raw))
    report["source_sha256"]=hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(report["status"])
if __name__=="__main__":main()
