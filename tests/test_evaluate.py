import unittest
import pandas as pd
from src.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def test_ordered_holdout(self):
        ratings = pd.DataFrame([
            (1,1,5),(2,2,5),(3,3,5),(1,2,4),
            (2,3,4),(3,1,4),(4,1,5),(4,2,4),
            (1,3,5),(2,1,5)
        ], columns=["user_id","book_id","rating"])
        result = evaluate(ratings, max_users=4, max_items=3, k=1)
        self.assertEqual(result["evaluated_users"], 2)
        self.assertEqual(result["train_rows"], 8)
        self.assertEqual(result["holdout_rows"], 2)
        for key in ("svd_recall","svd_precision","popularity_recall","popularity_precision"):
            self.assertAlmostEqual(result[key], 1.0)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            evaluate(pd.DataFrame(), k=0)
