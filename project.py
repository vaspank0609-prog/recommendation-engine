from collections import Counter

users = {
    1: {
        "name": "Ivan",
        "ratings": {
            101: 5,
            102: 4,
            103: 3,
        },
    },
    2: {
        "name": "Alex",
        "ratings": {
            101: 4,
            104: 5,
            105: 3,
        },
    },
}


def get_user_ratings(user_id):
    user = users.get(user_id)
    return user["ratings"] if user else None


def get_average_rating(user_id):
    ratings = get_user_ratings(user_id)
    if ratings:
        return sum(ratings.values()) / len(ratings)
    return None


def get_movie_rating(movie_id):
    total_rating = 0
    count = 0
    for user in users.values():
        if movie_id in user["ratings"]:
            total_rating += user["ratings"][movie_id]
            count += 1
    return total_rating / count if count > 0 else None


def add_rating(user_id, movie_id, rating):
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        raise ValueError("user_id должен быть положительным целым числом.")
    if (
        not isinstance(movie_id, int)
        or isinstance(movie_id, bool)
        or movie_id <= 0
    ):
        raise ValueError("movie_id должен быть положительным целым числом.")
    if not isinstance(rating, (int, float)) or isinstance(rating, bool):
        raise TypeError("Оценка должна быть числом.")
    if not (1 <= rating <= 5):
        raise ValueError("Оценка должна быть в диапазоне от 1 до 5.")
    if user_id not in users:
        raise ValueError(f"Пользователь с ID {user_id} не существует.")

    users[user_id]["ratings"][movie_id] = rating


def get_popular_movies(limit=5):
    movie_counts = Counter()
    for user in users.values():
        movie_counts.update(user["ratings"].keys())
    return movie_counts.most_common(limit)


def get_top_rated_movies(limit=5):
    mov_ratings = {}
    for user in users.values():
        for movie_id, rating in user["ratings"].items():
            mov_ratings.setdefault(movie_id, []).append(rating)

    avg_ratings = {
        movie_id: sum(ratings) / len(ratings)
        for movie_id, ratings in mov_ratings.items()
    }
    return sorted(avg_ratings.items(), key=lambda x: x[1], reverse=True)[:limit]


def get_user_statistics(user_id):
    user = users.get(user_id)
    if not user:
        return None

    ratings = user["ratings"].values()
    count = len(ratings)

    return {
        "user_id": user_id,
        "name": user["name"],
        "ratings_count": count,
        "average_rating": round(sum(ratings) / count, 2) if count > 0 else None,
        "highest_rating": max(ratings) if count > 0 else None,
        "lowest_rating": min(ratings) if count > 0 else None,
    }



if __name__ == "__main__":
    print("Популярные фильмы:", get_popular_movies())
    print("Топ фильмов по рейтингу:", get_top_rated_movies())
    print("Статистика Ivan:", get_user_statistics(1))


    add_rating(1, 104, 5)
    print("После добавления оценки:", get_user_statistics(1))

    try:
        add_rating(1, 101, 100)
    except ValueError as e:
        print("Ожидаемая ошибка (оценка > 5):", e)

    try:
        add_rating(999, 101, 5)
    except ValueError as e:
        print("Ожидаемая ошибка (нет пользователя):", e)
