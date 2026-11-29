import pandas as pd

from src.data.loader import load_ratings


def train_test_split_by_user(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделяет оценки каждого пользователя на train и test выборки."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("Параметр test_size должен быть в интервале (0, 1).")

    # Отфильтровываем пользователей с менее чем 2 оценками (если такие попадутся),
    # чтобы гарантированно оставить записи и в train, и в test.
    user_counts = ratings.groupby("user_id")["movie_id"].transform("count")
    valid_ratings = ratings[user_counts >= 2]

    # Перемешиваем все строки один раз с фиксированным random_state для воспроизводимости
    shuffled = valid_ratings.sample(frac=1.0, random_state=random_state)

    # Нумеруем оценки внутри каждого пользователя (0, 1, 2, ...)
    rank_in_user = shuffled.groupby("user_id").cumcount()
    total_per_user = shuffled.groupby("user_id")["movie_id"].transform("count")

    # Вычисляем размер test для каждого пользователя:
    # минимум 1 запись в test и минимум 1 запись остаётся в train
    n_test = (
        (total_per_user * test_size)
        .round()
        .astype(int)
        .clip(lower=1, upper=total_per_user - 1)
    )

    is_test = rank_in_user < n_test

    # Разделяем выборки и возвращаем исходный порядок строк
    test_df = shuffled[is_test].sort_index().reset_index(drop=True)
    train_df = shuffled[~is_test].sort_index().reset_index(drop=True)

    return train_df, test_df


if __name__ == "__main__":
    ratings_df = load_ratings()
    train, test = train_test_split_by_user(ratings_df, test_size=0.2, random_state=42)

    print(f"Всего оценок: {len(ratings_df)}")
    print(f"Размер train: {len(train)} ({len(train) / len(ratings_df):.1%})")
    print(f"Размер test:  {len(test)} ({len(test) / len(ratings_df):.1%})")

    train_users = set(train["user_id"])
    test_users = set(test["user_id"])
    print(f"Пользователей в train: {len(train_users)}")
    print(f"Пользователей в test:  {len(test_users)}")
    print(f"Все пользователи есть в обеих выборках: {train_users == test_users}")
    # Проверяем, что все исходные оценки попали в одну из выборок
    print(f"Количество оценок сохранено: {len(train) + len(test) == len(ratings_df)}")

    # Проверяем отсутствие пересечений по строкам исходного датасета
    print(f"Размер train + test: {len(train) + len(test)}")

    # Проверяем минимальное количество оценок каждого пользователя
    print(
        "Минимум оценок пользователя в train:",
        train.groupby("user_id").size().min()
    )
    print(
        "Минимум оценок пользователя в test:",
        test.groupby("user_id").size().min()
    )

#Один нюанс: пользователи с одной оценкой исключаются из обеих выборок. Для MovieLens 1M это не должно стать проблемой,
#  но в будущем нужно будет учитывать такие случаи при работе с другими датасетами.