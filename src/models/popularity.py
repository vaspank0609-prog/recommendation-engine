import pandas as pd

from src.data.loader import load_movies, load_ratings


# 1. Функция возвращает полный отсортированный рейтинг без top_n
def get_most_popular_movies(ratings: pd.DataFrame) -> pd.DataFrame:
    return (
        ratings.groupby("movie_id")
        .size()
        .reset_index(name="rating_count")
        .sort_values(
        ["rating_count", "movie_id"],
        ascending=[False, True],
        )
        .reset_index(drop=True)
    )


# 2. Добавлен параметр popular_movies, удалён повторный расчёт внутри функции
def recommend_popular_movies(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    popular_movies: pd.DataFrame,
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

    # Исключаем просмотренные фильмы из переданного датафрейма
    unwatched_popular = popular_movies[
        ~popular_movies["movie_id"].isin(watched_movies)
    ]

    # Добавляем названия
    result = pd.merge(
        unwatched_popular,
        movies,
        on="movie_id",
        how="inner",
    )

    return result[["movie_id", "title", "rating_count"]].head(top_n)


if __name__ == "__main__":
    ratings_df = load_ratings()
    movies_df = load_movies()

    popular_movies_df = get_most_popular_movies(ratings_df)

    test_user_id = 1

    watched_by_user = set(
        ratings_df.loc[
            ratings_df["user_id"] == test_user_id,
            "movie_id",
        ]
    )

    for n in (10, 20):
        recommendations = recommend_popular_movies(
            user_id=test_user_id,
            ratings=ratings_df,
            movies=movies_df,
            popular_movies=popular_movies_df,
            top_n=n,
        )

        assert len(recommendations) <= n

        recommended_ids = set(recommendations["movie_id"])

        assert watched_by_user.isdisjoint(recommended_ids), (
            "В рекомендациях присутствуют просмотренные фильмы!"
        )

        print(f"\nТоп-{n} рекомендаций:")
        print(recommendations.to_string(index=False))

    print("\nВсе проверки пройдены!")