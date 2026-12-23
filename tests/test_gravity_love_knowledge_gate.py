import unittest
from agape.gravity_love_knowledge_gate import evaluate

class GravityLoveGateTests(unittest.TestCase):
    def sample(self):
        return {"schema":"janus.agape.conceptual_knowledge.v1","scientific_boundary":"Любовь не является физической силой","status":"CONCEPTUAL_HYPOTHESIS_NOT_PHYSICAL_LAW","agape_learning_spec":{"training_status":"NOT_STARTED"},"examples":[{}, {}, {}],"interpretations":["Сохранение индивидуальности обоих"],"subjective_time_model":"subjective"}
    def test_valid_is_not_understanding(self):
        r=evaluate(self.sample())
        self.assertEqual(r["status"],"KNOWLEDGE_CONTRACT_PASS__MODEL_UNTESTED")
        self.assertFalse(r["understanding_proven"])
        self.assertFalse(r["weights_updated"])
    def test_physical_claim_fails_closed(self):
        x=self.sample();x["status"]="PHYSICAL_LAW"
        self.assertEqual(evaluate(x)["status"],"HOLD")
    def test_training_claim_fails_closed(self):
        x=self.sample();x["agape_learning_spec"]["training_status"]="TRAINED"
        self.assertEqual(evaluate(x)["status"],"HOLD")
if __name__=="__main__": unittest.main()
