import unittest
from agape.gravity_love_r2_intake import evaluate
class R2Gate(unittest.TestCase):
    def test_missing_evidence_fails_closed(self):
        self.assertEqual(evaluate({})["status"],"HOLD")
    def test_no_fake_exam(self):
        r=evaluate({})
        self.assertFalse(r["understanding_proven"])
        self.assertEqual(r["actual_model_responses"],[])
        self.assertFalse(r["weights_updated"])
if __name__=="__main__":unittest.main()
