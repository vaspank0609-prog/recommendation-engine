import pytest

from src.data.loader import load_movies, load_ratings


def test_load_ratings_reads_expected_columns(tmp_path):
    ratings_file = tmp_path / "ratings.dat"
    ratings_file.write_text("1::10::5::978300760\n2::20::3::978302109\n")

    ratings = load_ratings(ratings_file)

    assert ratings.columns.tolist() == ["user_id", "movie_id", "rating", "timestamp"]
    assert ratings.to_dict("records") == [
        {"user_id": 1, "movie_id": 10, "rating": 5, "timestamp": 978300760},
        {"user_id": 2, "movie_id": 20, "rating": 3, "timestamp": 978302109},
    ]


def test_load_movies_reads_expected_columns_and_latin1_title(tmp_path):
    movies_file = tmp_path / "movies.dat"
    movies_file.write_bytes("10::Amélie (2001)::Comedy|Romance\n".encode("latin-1"))

    movies = load_movies(movies_file)

    assert movies.columns.tolist() == ["movie_id", "title", "genres"]
    assert movies.iloc[0].to_dict() == {
        "movie_id": 10,
        "title": "Amélie (2001)",
        "genres": "Comedy|Romance",
    }


@pytest.mark.parametrize("loader", [load_ratings, load_movies])
def test_loader_raises_for_missing_file(loader, tmp_path):
    missing_file = tmp_path / "missing.dat"

    with pytest.raises(FileNotFoundError):
        loader(missing_file)
