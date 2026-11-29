def precision_at_k(
    recommended_movies: list[int],
    relevant_movies: set[int],
    k: int = 10,
) -> float:
    """Вычисляет долю релевантных фильмов среди первых k рекомендаций."""
    if k <= 0:
        return 0.0

    # Берём только первые k рекомендаций (на случай, если список длиннее)
    top_k = recommended_movies[:k]
    if not top_k:
        return 0.0

    # Считаем, сколько из рекомендованных фильмов попали в множество релевантных
    hits = len(set(top_k) & relevant_movies)
    return hits / len(top_k)


def recall_at_k(
    recommended_movies: list,
    relevant_movies: set,
    k: int = 10,
) -> float:
    """Вычисляет долю найденных релевантных фильмов от их общего числа у пользователя."""
    if k <= 0 or not relevant_movies:
        return 0.0

    top_k = recommended_movies[:k]
    hits = len(set(top_k) & relevant_movies)
    return hits / len(relevant_movies)


if __name__ == "__main__":
    # Проверка на примере из задания наставника
    # 10 рекомендаций, 7 совпадений с релевантными (всего релевантных 20)
    sample_recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    sample_relevant = {1, 2, 3, 4, 5, 6, 7} | set(range(101, 114))

    p_at_10 = precision_at_k(sample_recommended, sample_relevant, k=10)
    r_at_10 = recall_at_k(sample_recommended, sample_relevant, k=10)

    print(f"Precision@10: {p_at_10:.2f}")  # Ожидаем 0.70
    print(f"Recall@10: {r_at_10:.2f}")     # Ожидаем 0.35
