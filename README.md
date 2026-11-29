# Recommendation Engine

A movie recommendation project built with the MovieLens 1M dataset. It compares a popularity baseline with item-based collaborative filtering using the same per-user train/test split.

## Features

- Loads MovieLens 1M ratings and movie metadata from the original `.dat` files.
- Recommends unseen movies with a popularity baseline or item-based collaborative filtering.
- Evaluates both models on the same split with Precision@10 and Recall@10.
- Saves aggregate metrics to `results/model_comparison.csv`.
- Includes pytest coverage based on small synthetic data, so tests do not require MovieLens files.

## Technologies

- Python
- pandas
- scikit-learn
- pytest

## Project structure

```text
.
├── .gitignore
├── data/
│   └── raw/
│       └── .gitkeep
├── README.md
├── results/
│   └── model_comparison.csv
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── analysis.py
│   │   └── loader.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluate.py
│   │   ├── metrics.py
│   │   └── split.py
│   └── models/
│       ├── __init__.py
│       ├── item_based.py
│       └── popularity.py
├── tests/
│   ├── __init__.py
│   ├── test_evaluate.py
│   ├── test_loader.py
│   ├── test_metrics.py
│   ├── test_models.py
│   └── test_split.py
├── project.py
├── requirements.txt
└── VR.py
```

`project.py` is a standalone in-memory recommendation example. `VR.py` is a small data inspection script. Neither is required to run the evaluation.

## Dataset

This project uses [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), a benchmark dataset released by GroupLens with approximately one million ratings from 6,000 users across 4,000 movies. Download `ml-1m.zip` from the official page, extract it, and place these files in `data/raw/`:

```text
data/raw/ratings.dat
data/raw/movies.dat
```

The archive also contains `users.dat`, which this project does not currently load. The loader expects the original MovieLens `::`-separated format. Review the dataset's included README and usage terms before using or redistributing the data. The repository ignores files under `data/raw/`, so the dataset is not included in Git.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run the evaluation

From the project root, run:

```bash
python -m src.evaluation.evaluate
```

The command loads `ratings.dat` and `movies.dat`, creates a reproducible 80/20 split per user with random seed `42`, evaluates both models at `K = 10`, and writes the comparison to `results/model_comparison.csv`.

Users with fewer than two ratings are excluded by the split function so that eligible users have ratings in both train and test. During evaluation, only users with at least one test rating of 4 or higher are scored. The train set is used to build the popularity ranking and item similarity matrix; test ratings are used only to identify relevant movies and calculate metrics.

Run the automated tests with:

```bash
python -m pytest -q
```

The tests use synthetic DataFrames and do not require the MovieLens dataset. The current suite contains 32 tests.

## Recommendation algorithms

### Popularity-based recommendation

The popularity model counts how many ratings each movie has in the training data. Movies are ranked by descending rating count, with movie ID as the tie-breaker. For a known user, movies present in that user's training ratings are removed, and movie titles are joined from the metadata table.

Popularity is calculated once from the training split for the evaluation. The model does not use a user's rating values to personalize the order of the remaining movies.

### Item-based collaborative filtering

The model pivots training ratings into a user-by-movie matrix. Missing user/movie ratings are filled with zero. It then computes cosine similarity between movie columns:

\[
\operatorname{sim}(i,j) = \frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\|_2\,\|\mathbf{x}_j\|_2}
\]

Here, \(\mathbf{x}_i\) is the vector of training ratings for movie \(i\) across users. For a user \(u\) and candidate movie \(j\), the implementation calculates:

\[
\operatorname{score}(u,j) = \sum_{i \in I_u^{train}} r_{ui}\,\operatorname{sim}(i,j)
\]

where \(I_u^{train}\) is the set of movies rated by user \(u\) in the training data, and \(r_{ui}\) is that user's rating. Movies already rated in training are excluded, then the remaining candidates are sorted by descending score.

This is an unnormalized weighted sum: the implementation does not center ratings or divide by the sum of similarities. The score is a ranking value, not a probability.

## Evaluation metrics and results

Relevant movies are test-set movies with a rating of at least 4. Both models use the same train/test split, relevance rule, `K = 10`, and evaluated users.

- **Precision@K** is the number of relevant movies among the first `K` recommendations divided by the number of recommendations actually returned in that top-`K` list. If fewer than `K` recommendations are returned, the denominator is the number returned. It is zero when no recommendations are returned.
- **Recall@K** is the number of relevant movies among the first `K` recommendations divided by the total number of relevant test movies for that user. It is zero when the user has no relevant test movies.

The current results in `results/model_comparison.csv` are:

| Model | Precision@10 | Recall@10 | Evaluated users |
| --- | ---: | ---: | ---: |
| Popularity-Based Recommendation | 0.147832 | 0.086938 | 6019 |
| Item-Based Collaborative Filtering | 0.230088 | 0.158623 | 6019 |

These are the results of one fixed random split using seed `42`; they are not averaged across multiple runs.

## Limitations and possible next steps

- The recommendations use explicit ratings and do not incorporate movie genres or user attributes.
- Item-based recommendations require a known user with training ratings and candidates represented in the training similarity matrix.
- The popularity baseline requires the user to appear in the training data so it can exclude that user's watched movies.
- Users with fewer than two ratings are omitted from the split, and users without a rating of at least 4 in test are omitted from metric aggregation.
- Evaluation uses one random per-user split and one relevance threshold; results may change with another split or threshold.
- The project is a compact learning and portfolio project, not a production recommendation service.

Possible next steps include trying additional split seeds, adding a content-based baseline, and comparing alternative rating-weighting schemes for item-based scoring.
