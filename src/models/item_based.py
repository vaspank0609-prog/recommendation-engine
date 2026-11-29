import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src.data.loader import load_ratings, load_movies
from src.evaluation.split import train_test_split_by_user

def create_rating_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """Создаёт матрицу оценок пользователей и фильмов."""
    return ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating",
        fill_value=0.0,
    )

def calculate_item_similarity(
    rating_matrix: pd.DataFrame,
) -> pd.DataFrame:
    if rating_matrix.empty:
        raise ValueError("Матрица оценок пустая")

    similarity = cosine_similarity(rating_matrix.T)

    return pd.DataFrame(
        similarity,
        index=rating_matrix.columns,
        columns=rating_matrix.columns,
    )

def recommend_similar_movies(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    similarity_matrix: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Формирует рекомендации на основе сходства фильмов."""

    if top_n <= 0:
        raise ValueError("top_n должен быть больше 0")

    user_ratings = ratings.loc[ratings["user_id"] == user_id]

    if user_ratings.empty:
        raise ValueError(f"Пользователь {user_id} не найден")

    # Получаем просмотренные фильмы человеком по айди 
    watched_movies = set(user_ratings["movie_id"])

    # Оставляем фильмы которые крч присутствуют в матрице сходства
    available_ratings = user_ratings[
        user_ratings["movie_id"].isin(similarity_matrix.columns)
    ]

    if available_ratings.empty:
        return pd.DataFrame(
            columns=["movie_id", "title", "score"]
        )

    # Получаем оценки пользователя 
    user_scores = available_ratings.set_index("movie_id")["rating"]

    # считаем взвешенное сходство
    scores = (
        similarity_matrix[user_scores.index]
        .mul(user_scores, axis=1)
        .sum(axis=1)
    )

    # Исключаем просмотренные фильмы
    scores = scores.drop(
        labels=list(watched_movies),
        errors="ignore",
    )

    # Сортируем и выбираем топ-N
    recommendations = (
        scores.sort_values(ascending=False)
        .head(top_n)
        .rename("score")
        .reset_index()
        .rename(columns={"index": "movie_id"})
    )

    # Добавляем названия фильмов
    recommendations = recommendations.merge(
        movies[["movie_id", "title"]],
        on="movie_id",
        how="inner",
    )

    return recommendations[["movie_id", "title", "score"]]


if __name__ == "__main__":
    ratings = load_ratings()

    train, test = train_test_split_by_user(
        ratings,
        test_size=0.2,
        random_state=42,
    )

    rating_matrix = create_rating_matrix(train)

    print("Размер матрицы:", rating_matrix.shape)
    print("\nПервые 5 пользователей:")
    print(rating_matrix.head())

    similarity_matrix = calculate_item_similarity(rating_matrix)

    print("\nРазмер матрицы сходства:", similarity_matrix.shape)
    print("\nПервые 5 строк:")
    print(similarity_matrix.iloc[:5, :5])

    test_user_id = 1

    recommendations = recommend_similar_movies(
        user_id=test_user_id,
        ratings=train,
        movies=load_movies(),
        similarity_matrix=similarity_matrix,
        top_n=10,
    )

    print("\nРекомендации для пользователя:", test_user_id)
    print(recommendations.to_string(index=False))