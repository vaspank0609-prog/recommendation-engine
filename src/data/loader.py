from pathlib import Path

import pandas as pd


# Корневая директория проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Директория с исходными данными
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_ratings(
    file_path: str | Path = RAW_DATA_DIR / "ratings.dat",
) -> pd.DataFrame:
    """Загружает оценки пользователей из ratings.dat."""

    return pd.read_csv(
        file_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )


def load_movies(
    file_path: str | Path = RAW_DATA_DIR / "movies.dat",
) -> pd.DataFrame:
    """Загружает информацию о фильмах из movies.dat."""

    return pd.read_csv(
        file_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"],
    )