from pathlib import Path

import pandas as pd

from src.evaluation.metrics import precision_at_k, recall_at_k
from src.models.item_based import (
    calculate_item_similarity,
    create_rating_matrix,
    recommend_similar_movies,
)
from src.models.popularity import (
    get_most_popular_movies,
    recommend_popular_movies,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "model_comparison.csv"
DEFAULT_K = 10
RELEVANCE_THRESHOLD = 4


def _get_relevant_movies(
    test: pd.DataFrame,
    user_id: int,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
) -> set[int]:
    """Return the movies a user rated at or above the relevance threshold."""
    return set(
        test.loc[
            (test["user_id"] == user_id)
            & (test["rating"] >= relevance_threshold),
            "movie_id",
        ]
    )


def evaluate_popularity_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    movies: pd.DataFrame,
    k: int = DEFAULT_K,
) -> pd.DataFrame:
    """Evaluate popularity recommendations for users with relevant test items.

    Popularity ranking and watched-item filtering use only ``train``. The
    returned frame contains one row per evaluated user.
    """
    if k <= 0:
        raise ValueError("Параметр k должен быть больше 0")

    popular_movies = get_most_popular_movies(train)
    users = test["user_id"].drop_duplicates()
    results: list[dict[str, int | float]] = []

    for user_id in users:
        relevant_movies = _get_relevant_movies(test, user_id)
        if not relevant_movies:
            continue

        recommendations = recommend_popular_movies(
            user_id=user_id,
            ratings=train,
            movies=movies,
            popular_movies=popular_movies,
            top_n=k,
        )
        recommended_movie_ids = recommendations["movie_id"].tolist()
        results.append(
            {
                "user_id": user_id,
                f"precision@{k}": precision_at_k(
                    recommended_movie_ids, relevant_movies, k
                ),
                f"recall@{k}": recall_at_k(
                    recommended_movie_ids, relevant_movies, k
                ),
            }
        )

    return pd.DataFrame(
        results,
        columns=["user_id", f"precision@{k}", f"recall@{k}"],
    )


def evaluate_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    movies: pd.DataFrame,
    k: int = DEFAULT_K,
    output_path: str | Path = DEFAULT_RESULTS_PATH,
) -> pd.DataFrame:
    """Compare popularity and item-based CF on the same train/test split.

    Both models are fitted from ``train`` only. Test ratings are used only to
    select relevant items and calculate metrics. The aggregate comparison is
    written to ``output_path`` and returned.
    """
    if k <= 0:
        raise ValueError("Параметр k должен быть больше 0")

    # Build both model artifacts from train only, once for the full evaluation.
    popular_movies = get_most_popular_movies(train)
    rating_matrix = create_rating_matrix(train)
    similarity_matrix = calculate_item_similarity(rating_matrix)

    # A single shared user set guarantees that the two models use identical
    # relevance labels and that users without relevant test items are omitted.
    users = [
        user_id
        for user_id in test["user_id"].drop_duplicates()
        if _get_relevant_movies(test, user_id)
    ]
    per_model: dict[str, list[tuple[float, float]]] = {
        "Popularity-Based Recommendation": [],
        "Item-Based Collaborative Filtering": [],
    }

    for user_id in users:
        relevant_movies = _get_relevant_movies(test, user_id)
        recommendations_by_model = {
            "Popularity-Based Recommendation": recommend_popular_movies(
                user_id=user_id,
                ratings=train,
                movies=movies,
                popular_movies=popular_movies,
                top_n=k,
            ),
            "Item-Based Collaborative Filtering": recommend_similar_movies(
                user_id=user_id,
                ratings=train,
                movies=movies,
                similarity_matrix=similarity_matrix,
                top_n=k,
            ),
        }

        for model_name, recommendations in recommendations_by_model.items():
            recommended_movie_ids = recommendations["movie_id"].tolist()
            per_model[model_name].append(
                (
                    precision_at_k(recommended_movie_ids, relevant_movies, k),
                    recall_at_k(recommended_movie_ids, relevant_movies, k),
                )
            )

    rows = []
    for model_name, user_metrics in per_model.items():
        precision_values = [metrics[0] for metrics in user_metrics]
        recall_values = [metrics[1] for metrics in user_metrics]
        rows.append(
            {
                "model": model_name,
                "precision_at_10": (
                    sum(precision_values) / len(precision_values)
                    if precision_values
                    else 0.0
                ),
                "recall_at_10": (
                    sum(recall_values) / len(recall_values)
                    if recall_values
                    else 0.0
                ),
                "evaluated_users": len(users),
            }
        )

    comparison = pd.DataFrame(
        rows,
        columns=["model", "precision_at_10", "recall_at_10", "evaluated_users"],
    )
    result_path = Path(output_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(result_path, index=False)
    return comparison


if __name__ == "__main__":
    from src.data.loader import load_movies, load_ratings
    from src.evaluation.split import train_test_split_by_user

    ratings = load_ratings()
    movies = load_movies()
    train, test = train_test_split_by_user(
        ratings,
        test_size=0.2,
        random_state=42,
    )
    comparison = evaluate_models(train, test, movies, k=DEFAULT_K)
    print(comparison.to_string(index=False))
    print(f"\nРезультаты сохранены в: {DEFAULT_RESULTS_PATH}")
