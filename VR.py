from src.data.loader import load_ratings, load_movies


ratings = load_ratings()
movies = load_movies()

print("Оценки:")
print(ratings.head())

print("\nФильмы:")
print(movies.head())

print("\nРазмер ratings:", ratings.shape)
print("Размер movies:", movies.shape)