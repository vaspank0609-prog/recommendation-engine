import pandas as pd

# Загрузка датасета
ratings = pd.read_csv(
    "data/raw/ratings.dat",
    sep="::",
    engine="python",
    names=["user_id", "movie_id", "rating", "timestamp"],
    encoding="latin-1"
)

# Первые 10 записей
print("\nПервые 10 записей:")
print(ratings.head(10))

# Размер таблицы
print("\nРазмер таблицы:")
print(ratings.shape)

# Информация о таблице
print("\nИнформация о таблице:")
ratings.info()

# Количество уникальных значений
print("\nУникальные значения:")
print(ratings.nunique())

# Количество пользователей
print("\nКоличество пользователей:")
print(ratings["user_id"].nunique())

# Количество фильмов
print("\nКоличество фильмов:")
print(ratings["movie_id"].nunique())

# Средняя оценка
print("\nСредняя оценка:")
print(ratings["rating"].mean())

# Распределение оценок
print("\nРаспределение оценок:")
print(ratings["rating"].value_counts().sort_index())

# Проверка пропусков
print("\nКоличество пропусков:")
print(ratings.isnull().sum())


# Найди 10 пользователей, которые оставили больше всего оценок.
print("\nТоп 10 пользователей по количеству оценок:")
print(ratings["user_id"].value_counts().head(10))

# Найди 10 самых популярных фильмов.
print("\nТоп 10 самых популярных фильмов:")
print(ratings["movie_id"].value_counts().head(10))

print("\nПолучи таблицу, содержащую только оценки 5:")
print(ratings[ratings["rating"] == 5])


print("\nНайди минимальную и максимальную оценку.")
print("Минимальная оценка:", ratings["rating"].min())
print("Максимальная оценка:", ratings["rating"].max())

from pathlib import Path
import pandas as pd


def load_ratings(file_path: str | Path = "data/raw/ratings.dat") -> pd.DataFrame:
    """Загружает файл ratings.dat в DataFrame."""
    return pd.read_csv(
        file_path,
        sep="::",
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


# Задание 1. Средняя оценка каждого фильма
def get_movie_average_ratings(ratings: pd.DataFrame) -> pd.Series:
    return ratings.groupby("movie_id")["rating"].mean()


# Задание 2. Количество оценок каждого фильма
def get_movie_rating_counts(ratings: pd.DataFrame) -> pd.Series:
    return ratings.groupby("movie_id")["rating"].count()


# Задание 3. Средняя оценка каждого пользователя
def get_user_average_ratings(ratings: pd.DataFrame) -> pd.Series:
    return ratings.groupby("user_id")["rating"].mean()


# Задание 4. 10 фильмов с самой высокой средней оценкой
def get_top_rated_movies(ratings: pd.DataFrame, top_n: int = 10) -> pd.Series:
    return (
        ratings.groupby("movie_id")["rating"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )


# Задание 5. 10 пользователей с самой высокой средней оценкой
def get_top_generous_users(ratings: pd.DataFrame, top_n: int = 10) -> pd.Series:
    return (
        ratings.groupby("user_id")["rating"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )


if __name__ == "__main__":
    ratings_df = load_ratings()

    print("1. Средняя оценка каждого фильма (первые 5):")
    print(get_movie_average_ratings(ratings_df).head(), "\n")

    print("2. Количество оценок каждого фильма (первые 5):")
    print(get_movie_rating_counts(ratings_df).head(), "\n")

    print("3. Средняя оценка каждого пользователя (первые 5):")
    print(get_user_average_ratings(ratings_df).head(), "\n")

    print("4. Топ-10 фильмов с самой высокой средней оценкой:")
    print(get_top_rated_movies(ratings_df), "\n")

    print("5. Топ-10 пользователей с самой высокой средней оценкой:")
    print(get_top_generous_users(ratings_df))
