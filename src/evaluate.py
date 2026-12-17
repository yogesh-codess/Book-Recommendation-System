"""Evaluate ordered Goodbooks-10k ratings without fitting on the holdout."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


def evaluate(ratings, max_users=2000, max_items=2000, k=10):
    if not 0 < k or min(max_users, max_items) < 2:
        raise ValueError("Positive k and at least two users/items required")
    ratings = ratings[["user_id", "book_id", "rating"]].drop_duplicates(
        ["user_id", "book_id"], keep="first")
    cut = int(len(ratings) * .8)
    train, test = ratings.iloc[:cut], ratings.iloc[cut:]
    # Resolve equal-frequency IDs explicitly, independent of hash/group order.
    users = train.user_id.value_counts().sort_index().sort_values(
        ascending=False, kind="stable").head(max_users).index
    items = train.book_id.value_counts().sort_index().sort_values(
        ascending=False, kind="stable").head(max_items).index
    train = train[train.user_id.isin(users) & train.book_id.isin(items)]
    u = {v: i for i, v in enumerate(users)}
    b = {v: i for i, v in enumerate(items)}
    mat = csr_matrix((train.rating.to_numpy(dtype=float),
                      (train.user_id.map(u), train.book_id.map(b))),
                     shape=(len(u), len(b)))
    if min(mat.shape) < 2:
        raise ValueError("Insufficient training data")
    svd = TruncatedSVD(n_components=min(50, min(mat.shape)-1), random_state=42)
    factors = svd.fit_transform(mat)
    popularity = np.asarray((mat > 0).sum(axis=0)).ravel()
    totals = np.zeros(4)
    count = 0
    positive = test[test.rating >= 4]
    for uid, group in positive.groupby("user_id"):
        if uid not in u:
            continue
        idx = u[uid]
        seen = set(mat[idx].indices)
        relevant = {b[x] for x in group.book_id if x in b} - seen
        if not relevant or not seen:
            continue
        candidates = np.array(sorted(set(range(len(b))) - seen), dtype=int)
        if not len(candidates):
            continue
        scores = factors[idx] @ svd.components_
        for j, ranking in enumerate((scores, popularity)):
            top = candidates[np.argsort(-ranking[candidates], kind="stable")[:k]]
            hits = len(set(top) & relevant)
            totals[2*j] += hits / len(relevant)
            totals[2*j+1] += hits / len(top)
        count += 1
    if not count:
        raise ValueError("No eligible warm-start holdout users")
    return dict(zip(["svd_recall", "svd_precision", "popularity_recall",
                     "popularity_precision"], (totals/count).tolist()),
                k=k, evaluated_users=count, train_rows=len(train),
                holdout_rows=len(test), positive_holdout_users=int(positive.user_id.nunique()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", required=True, help="Chronologically ordered ratings CSV")
    args = parser.parse_args()
    print(json.dumps(evaluate(pd.read_csv(args.ratings)), indent=2))
