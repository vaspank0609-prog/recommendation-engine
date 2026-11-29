import pandas as pd
import pandas.testing as pdt

from src.evaluation.split import train_test_split_by_user


def sample_ratings():
    return pd.DataFrame(
        [
            (1, 10, 5), (1, 11, 4), (1, 12, 3), (1, 13, 2),
            (2, 20, 5), (2, 21, 4), (2, 22, 3),
            (3, 30, 5),
        ],
        columns=["user_id", "movie_id", "rating"],
    )


def test_split_is_reproducible():
    ratings = sample_ratings()

    first_train, first_test = train_test_split_by_user(ratings, random_state=17)
    second_train, second_test = train_test_split_by_user(ratings, random_state=17)

    pdt.assert_frame_equal(first_train, second_train)
    pdt.assert_frame_equal(first_test, second_test)


def test_split_has_no_shared_rows_and_preserves_columns():
    ratings = sample_ratings()
    train, test = train_test_split_by_user(ratings, random_state=17)

    train_rows = set(map(tuple, train.to_numpy()))
    test_rows = set(map(tuple, test.to_numpy()))
    assert train_rows.isdisjoint(test_rows)
    assert train.columns.tolist() == ratings.columns.tolist()
    assert test.columns.tolist() == ratings.columns.tolist()
    assert len(train) + len(test) == 7


def test_split_excludes_users_with_only_one_rating():
    train, test = train_test_split_by_user(sample_ratings(), random_state=17)

    assert 3 not in set(train["user_id"])
    assert 3 not in set(test["user_id"])


def test_split_keeps_each_eligible_users_in_train_and_test():
    train, test = train_test_split_by_user(sample_ratings(), random_state=17)

    assert set(train["user_id"]) == {1, 2}
    assert set(test["user_id"]) == {1, 2}
    assert train.groupby("user_id").size().min() >= 1
    assert test.groupby("user_id").size().min() >= 1


def test_split_does_not_duplicate_a_rating_across_train_and_test():
    ratings = sample_ratings()
    train, test = train_test_split_by_user(ratings, random_state=17)
    source_pairs = set(zip(ratings["user_id"], ratings["movie_id"]))

    assert set(zip(train["user_id"], train["movie_id"])) <= source_pairs
    assert set(zip(test["user_id"], test["movie_id"])) <= source_pairs
    assert set(zip(train["user_id"], train["movie_id"])).isdisjoint(
        set(zip(test["user_id"], test["movie_id"]))
    )
