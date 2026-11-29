import pandas as pd
import pandas.testing as pdt

from src.evaluation import evaluate as evaluation


def evaluation_data():
    train = pd.DataFrame(
        [
            (1, 10, 5), (1, 20, 4),
            (2, 10, 4), (2, 30, 5),
            (3, 20, 3), (3, 30, 2),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    test = pd.DataFrame(
        [(1, 30, 5), (2, 20, 4), (3, 10, 2)],
        columns=["user_id", "movie_id", "rating"],
    )
    movies = pd.DataFrame(
        [(10, "A"), (20, "B"), (30, "C"), (40, "D")],
        columns=["movie_id", "title"],
    )
    return train, test, movies


def test_both_models_use_same_relevant_user_set_and_csv_schema(tmp_path):
    train, test, movies = evaluation_data()
    output_path = tmp_path / "results" / "comparison.csv"

    result = evaluation.evaluate_models(train, test, movies, output_path=output_path)

    assert result.columns.tolist() == [
        "model", "precision_at_10", "recall_at_10", "evaluated_users"
    ]
    assert result["model"].tolist() == [
        "Popularity-Based Recommendation",
        "Item-Based Collaborative Filtering",
    ]
    assert result["evaluated_users"].tolist() == [2, 2]
    assert output_path.is_file()
    pdt.assert_frame_equal(pd.read_csv(output_path), result)


def test_evaluation_builds_both_models_from_train_only(monkeypatch, tmp_path):
    train, test, movies = evaluation_data()
    original_popularity = evaluation.get_most_popular_movies
    original_matrix = evaluation.create_rating_matrix
    seen = {}

    def capture_popularity(ratings):
        seen["popularity_ratings"] = ratings.copy()
        return original_popularity(ratings)

    def capture_matrix(ratings):
        seen["matrix_ratings"] = ratings.copy()
        return original_matrix(ratings)

    monkeypatch.setattr(evaluation, "get_most_popular_movies", capture_popularity)
    monkeypatch.setattr(evaluation, "create_rating_matrix", capture_matrix)

    evaluation.evaluate_models(
        train, test, movies, output_path=tmp_path / "comparison.csv"
    )

    pdt.assert_frame_equal(seen["popularity_ratings"], train)
    pdt.assert_frame_equal(seen["matrix_ratings"], train)


def test_popularity_evaluator_passes_precomputed_popularity(monkeypatch):
    train, test, movies = evaluation_data()
    original_recommend = evaluation.recommend_popular_movies
    call_count = 0

    def capture_recommend(**kwargs):
        nonlocal call_count
        call_count += 1
        assert "popular_movies" in kwargs
        return original_recommend(**kwargs)

    monkeypatch.setattr(evaluation, "recommend_popular_movies", capture_recommend)
    result = evaluation.evaluate_popularity_model(train, test, movies)

    assert call_count == 2
    assert result["user_id"].tolist() == [1, 2]


