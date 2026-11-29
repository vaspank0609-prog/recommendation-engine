import pandas as pd

from src.data.loader import get_most_popular_movies, load_movies, load_ratings


def recommend_popular_movies(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:

    if top_n <= 0:
        raise ValueError("top_n должен быть больше 0")

    if user_id not in ratings["user_id"].values:
        raise ValueError(f"Пользователь с ID={user_id} не найден")

    # Находим просмотренные фильмы
    watched_movies = set(
        ratings.loc[ratings["user_id"] == user_id, "movie_id"]
    )

    # Получаем популярные фильмы
    popular_movies = get_most_popular_movies(
        ratings,
        top_n=len(movies)
    )

    # Исключаем просмотренные фильмы
    unwatched_popular = popular_movies[
        ~popular_movies["movie_id"].isin(watched_movies)
    ]

    # Добавляем названия
    result = pd.merge(
        unwatched_popular,
        movies,
        on="movie_id",
        how="inner"
    )

    return result[
        ["movie_id", "title", "rating_count"]
    ].head(top_n)



if __name__ == "__main__":
    ratings_df = load_ratings()
    movies_df = load_movies()

    test_user_id = 1
    recommendations = recommend_popular_movies(
        user_id=test_user_id,
        ratings=ratings_df,
        movies=movies_df,
        top_n=10,
    )

    print(f"Топ-10 рекомендаций для пользователя ID={test_user_id}:")
    print(recommendations.to_string(index=False))
