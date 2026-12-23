"""Read-only AGAPE conceptual knowledge gate; no gradient updates or promotion."""
import argparse, json, hashlib, urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/78c431cf0471630c4a0a3625859139694fd36ebe/data/%D0%93%D1%80%D0%B0%D0%B2%D0%B8%D1%82%D0%B0%D1%86%D0%B8%D1%8F%20%D0%BB%D1%8E%D0%B1%D0%B2%D0%B8.json"
SCHEMA = "janus.agape.conceptual_knowledge.v1"

def evaluate(record):
    checks = {
        "schema": record.get("schema") == SCHEMA,
        "scientific_boundary": "не" in record.get("scientific_boundary", "").lower(),
        "conceptual_not_physical": record.get("status") == "CONCEPTUAL_HYPOTHESIS_NOT_PHYSICAL_LAW",
        "no_training_claim": record.get("agape_learning_spec", {}).get("training_status") == "NOT_STARTED",
        "questions_present": len(record.get("examples", [])) >= 3,
        "reciprocity_and_autonomy": any("индивидуальност" in s for s in record.get("interpretations", [])),
        "subjective_time": "subjective_time_model" in record,
    }
    return {"schema":"janus.agape.gravity_love.knowledge_gate.v1","status":"KNOWLEDGE_CONTRACT_PASS__MODEL_UNTESTED" if all(checks.values()) else "HOLD","checks":checks,"weights_updated":False,"independent_maat":False,"understanding_proven":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    raw=args.input.read_bytes()
    record=json.loads(raw)
    report=evaluate(record)
    report["source_sha256"]=hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(report["status"])

if __name__=="__main__":
    main()
