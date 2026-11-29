import pandas as pd
import pytest

from src.models.item_based import (
    calculate_item_similarity,
    create_rating_matrix,
    recommend_similar_movies,
)
from src.models.popularity import get_most_popular_movies, recommend_popular_movies


@pytest.fixture
def ratings():
    return pd.DataFrame(
        [
            (1, 10, 5),
            (1, 20, 4),
            (2, 10, 4),
            (2, 30, 5),
            (3, 10, 3),
            (3, 30, 4),
        ],
        columns=["user_id", "movie_id", "rating"],
    )


@pytest.fixture
def movies():
    return pd.DataFrame(
        [(10, "A"), (20, "B"), (30, "C"), (40, "D")],
        columns=["movie_id", "title"],
    )


def test_create_rating_matrix_has_users_movies_and_ratings(ratings):
    matrix = create_rating_matrix(ratings)

    assert matrix.index.tolist() == [1, 2, 3]
    assert matrix.columns.tolist() == [10, 20, 30]
    assert matrix.loc[1, 10] == 5
    assert matrix.loc[1, 30] == 0


def test_calculate_item_similarity_is_symmetric_with_unit_diagonal(ratings):
    similarity = calculate_item_similarity(create_rating_matrix(ratings))

    assert similarity.index.tolist() == [10, 20, 30]
    assert similarity.columns.tolist() == [10, 20, 30]
    assert similarity.loc[10, 30] == pytest.approx(similarity.loc[30, 10])
    assert similarity.loc[10, 10] == pytest.approx(1.0)


def test_item_recommendations_rank_unseen_movies_and_exclude_watched(ratings, movies):
    similarity = calculate_item_similarity(create_rating_matrix(ratings))

    recommendations = recommend_similar_movies(1, ratings, movies, similarity, top_n=5)

    assert recommendations["movie_id"].tolist() == [30]
    assert set(recommendations["movie_id"]).isdisjoint({10, 20})
    assert recommendations.iloc[0]["title"] == "C"


def test_item_recommendations_reject_unknown_user(ratings, movies):
    similarity = calculate_item_similarity(create_rating_matrix(ratings))

    with pytest.raises(ValueError, match="не найден"):
        recommend_similar_movies(999, ratings, movies, similarity)


@pytest.mark.parametrize("top_n", [0, -1])
def test_item_recommendations_reject_nonpositive_top_n(ratings, movies, top_n):
    similarity = calculate_item_similarity(create_rating_matrix(ratings))

    with pytest.raises(ValueError, match="top_n"):
        recommend_similar_movies(1, ratings, movies, similarity, top_n=top_n)


def test_item_similarity_rejects_empty_matrix():
    with pytest.raises(ValueError, match="пустая"):
        calculate_item_similarity(create_rating_matrix(pd.DataFrame(
            columns=["user_id", "movie_id", "rating"]
        )))


def test_item_recommendations_return_empty_frame_when_user_items_are_unavailable(movies):
    ratings = pd.DataFrame([(1, 99, 5)], columns=["user_id", "movie_id", "rating"])
    similarity = pd.DataFrame([[1.0]], index=[10], columns=[10])

    recommendations = recommend_similar_movies(1, ratings, movies, similarity)

    assert recommendations.empty
    assert recommendations.columns.tolist() == ["movie_id", "title", "score"]


def test_popularity_ranking_uses_rating_counts_and_tie_breaks_by_id():
    ratings = pd.DataFrame(
        [(1, 3, 5), (2, 3, 4), (3, 3, 2), (1, 1, 5), (2, 1, 3), (1, 2, 4), (2, 2, 4)],
        columns=["user_id", "movie_id", "rating"],
    )

    popular = get_most_popular_movies(ratings)

    assert popular[["movie_id", "rating_count"]].values.tolist() == [[3, 3], [1, 2], [2, 2]]


def test_popularity_recommendations_exclude_watched_and_follow_ranking(ratings, movies):
    popular = get_most_popular_movies(ratings)

    recommendations = recommend_popular_movies(1, ratings, movies, popular, top_n=3)

    assert recommendations["movie_id"].tolist() == [30]
    assert recommendations["movie_id"].is_unique


def test_popularity_recommendations_reject_unknown_user(ratings, movies):
    popular = get_most_popular_movies(ratings)

    with pytest.raises(ValueError, match="не найден"):
        recommend_popular_movies(999, ratings, movies, popular)


@pytest.mark.parametrize("top_n", [0, -1])
def test_popularity_recommendations_reject_nonpositive_top_n(ratings, movies, top_n):
    popular = get_most_popular_movies(ratings)

    with pytest.raises(ValueError, match="top_n"):
        recommend_popular_movies(1, ratings, movies, popular, top_n=top_n)
