import pandas as pd
import pytest
from src.evaluate import evaluate

def test_ordered_holdout():
    ratings = pd.DataFrame([
        (1,1,5),(2,2,5),(3,3,5),(1,2,4),
        (2,3,4),(3,1,4),(4,1,5),(4,2,4),
        (1,3,5),(2,1,5)
    ], columns=["user_id","book_id","rating"])
    result = evaluate(ratings, max_users=4, max_items=3, k=1)
    assert result["evaluated_users"] == 2
    assert result["train_rows"] == 8
    assert result["holdout_rows"] == 2
    for key in ("svd_recall","svd_precision","popularity_recall","popularity_precision"):
        assert result[key] == pytest.approx(1.0)

def test_invalid_k():
    with pytest.raises(ValueError):
        evaluate(pd.DataFrame(), k=0)
