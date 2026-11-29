from pathlib import Path
import pandas as pd


def load_ratings(file_path: str | Path = "data/raw/ratings.dat") -> pd.DataFrame:
    """Загружает файл ratings.dat в DataFrame."""
    return pd.read_csv(
        file_path,
        sep="::",
        encoding="latin-1",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )


def load_movies(file_path: str | Path = "data/raw/movies.dat") -> pd.DataFrame:
    """Загружает файл movies.dat в DataFrame."""
    return pd.read_csv(
        file_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"],
    )


# Задание 1. Улучшение рейтинга (фильтр минимум 50 оценок)
def get_top_rated_movies(
    ratings: pd.DataFrame, min_ratings: int = 50, top_n: int = 10
) -> pd.DataFrame:
    movie_stats = ratings.groupby("movie_id")["rating"].agg(
        average_rating="mean",
        rating_count="count",
    )
    filtered = movie_stats[movie_stats["rating_count"] >= min_ratings]
    return filtered.sort_values(by="average_rating", ascending=False).head(top_n)


# Задание 2. Использование agg() для получения сводной статистики фильмов
def get_movie_statistics(ratings: pd.DataFrame) -> pd.DataFrame:
    return (
        ratings.groupby("movie_id")["rating"]
        .agg(
            average_rating="mean",
            rating_count="count",
            min_rating="min",
            max_rating="max",
        )
        .reset_index()
    )


# Задание 3. Объединение таблиц оценок и фильмов
def merge_ratings_movies(
    ratings: pd.DataFrame, movies: pd.DataFrame
) -> pd.DataFrame:
    return pd.merge(ratings, movies, on="movie_id", how="left")


# Задание 4. Аналитика жанров
def analyze_genres(
    ratings: pd.DataFrame, movies: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    # 1. Сколько уникальных фильмов в каждом жанре (считаем по таблице movies)
    movies_exploded = movies.assign(genre=movies["genres"].str.split("|")).explode("genre")
    movies_per_genre = (
        movies_exploded.groupby("genre")["movie_id"]
        .count()
        .reset_index(name="movie_count")
        .sort_values(by="movie_count", ascending=False)
    )

    # 2. Средняя оценка и количество оценок по жанрам (считаем по объединённой таблице)
    merged = merge_ratings_movies(ratings, movies)
    ratings_exploded = merged.assign(genre=merged["genres"].str.split("|")).explode("genre")

    genre_rating_stats = (
        ratings_exploded.groupby("genre")["rating"]
        .agg(
            average_rating="mean",
            rating_count="count",
        )
        .reset_index()
    )

    top_rated_genres = genre_rating_stats.sort_values(
        by="average_rating", ascending=False
    )
    most_popular_genres = genre_rating_stats.sort_values(
        by="rating_count", ascending=False
    )

    return {
        "movies_per_genre": movies_per_genre,
        "top_rated_genres": top_rated_genres,
        "most_popular_genres": most_popular_genres,
    }




# Найти самые популярные фильмы
def get_most_popular_movies(
    ratings: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    return (
        ratings.groupby("movie_id")["rating"]
        .count()
        .reset_index(name="rating_count")
        .sort_values(by="rating_count", ascending=False)
        .head(top_n)
    )


# Добавить названия фильмов к списку популярных
def get_most_popular_movies_with_titles(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    popular = get_most_popular_movies(ratings, top_n=top_n)
    merged = pd.merge(popular, movies, on="movie_id", how="inner")
    return merged[["movie_id", "title", "rating_count"]]


#Найти активных пользователей
def get_active_users(
    ratings: pd.DataFrame,
    min_ratings: int = 100,
) -> pd.DataFrame:
    user_counts = (
        ratings.groupby("user_id")["rating"]
        .count()
        .reset_index(name="rating_count")
    )
    active_users = user_counts[user_counts["rating_count"] >= min_ratings]
    return active_users.sort_values(by="rating_count", ascending=False)


if __name__ == "__main__":
    ratings_df = load_ratings()
    movies_df = load_movies()

    print("1. Топ-10 фильмов (минимум 50 оценок):")
    top_movies = get_top_rated_movies(ratings_df)
    print(pd.merge(top_movies.reset_index(), movies_df, on="movie_id")[["title", "average_rating", "rating_count"]], "\n")

    print("2. Статистика по фильмам (первые 5):")
    print(get_movie_statistics(ratings_df).head(), "\n")

    print("3. Объединённая таблица (первые 5):")
    merged_df = merge_ratings_movies(ratings_df, movies_df)
    print(merged_df.head(), "\n")

    print("4. Аналитика жанров:")
    genre_analysis = analyze_genres(ratings_df, movies_df)
    print("--- Количество фильмов по жанрам ---")
    print(genre_analysis["movies_per_genre"].head(), "\n")
    print("--- Жанры с самыми высокими оценками ---")
    print(genre_analysis["top_rated_genres"].head(), "\n")
    print("--- Самые популярные жанры по числу оценок ---")
    print(genre_analysis["most_popular_genres"].head())
