# Book recommendation — training and Streamlit app

Quick steps

1. Create a virtual env and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Train the model (this reads `data/ratings.csv` and `data/books.csv`):

```bash
python -m src.train --ratings data/ratings.csv --books data/books.csv --out model/svd_model.pkl
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

Notes
- The trainer limits memory by selecting the most active users and items (configurable with `--max-users` and `--max-items`).
- The model is a simple TruncatedSVD approximation; it's fast and easy to run locally.

## Reproducible evaluation

The independent evaluation uses [Goodbooks-10k by Zygmunt Zając](https://github.com/zygmuntz/goodbooks-10k), published under [CC BY-SA 4.0](https://github.com/zygmuntz/goodbooks-10k/blob/master/LICENSE). The upstream README documents chronological rating order. The provenance of the original bundled local data has not been established; the results below apply only to the downloaded upstream ratings, not the bundled model or Streamlit app.

Run the regression tests with `python -m unittest discover -s tests -v`. For evaluation, download the upstream ratings.csv and run `python -m src.evaluate --ratings ratings.csv`. The [CI workflow](https://github.com/yogesh-codess/Book-Recommendation-System/actions/runs/50114717776) records the input checksum and uploads the JSON results. The verified input SHA-256 was `1ee8a97172bd6d97147a30d9cfb3029ac240bd27ba2aa9365981c051c65113f8`.

The evaluator splits ordered interactions 80/20, selects up to 2,000 users and 2,000 books using training data only, fits SVD on training ratings, and excludes previously seen books. Relevance is a held-out rating of at least four stars. Metrics are macro-averaged over eligible warm-start users, with recall restricted to relevant books in the training catalog.

| Model | Precision@10 | Recall@10 |
| --- | ---: | ---: |
| Popularity baseline | 0.4418% | 1.3084% |
| TruncatedSVD | 0.9237% | 2.6823% |

Measured on 17 December 2026: 263,047 retained training interactions, 1,195,296 holdout interactions, 249 evaluated users out of 31,604 users with positive holdout ratings. Five regression tests passed in the same workflow. Absolute performance and evaluation coverage are low; these results do not establish cold-start performance or general recommendation quality. The download currently uses a mutable upstream branch; compare its checksum before reproducing the reported numbers.
