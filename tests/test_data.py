"""Tests for make_split, using a tiny fake table (no raw data needed)."""

import pandas as pd
import pytest

from src import data
from src.data import ID_COL, TARGET


@pytest.fixture()
def fake_split(tmp_path, monkeypatch):
    n = 1000
    fake = pd.DataFrame({ID_COL: range(n), TARGET: [1 if i % 10 == 0 else 0 for i in range(n)]})
    # Point the module at fake data and a temp folder so tests never touch real files
    monkeypatch.setattr(data, "load_application", lambda: fake)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(data, "TRAIN_PATH", tmp_path / "train.csv")
    monkeypatch.setattr(data, "HOLDOUT_PATH", tmp_path / "holdout.csv")
    return fake, *data.make_split()


def test_split_has_no_overlap_and_keeps_all_rows(fake_split) -> None:
    fake, train, holdout = fake_split
    assert len(train) + len(holdout) == len(fake)
    assert len(holdout) == 200  # exactly 20%
    assert set(train[ID_COL]).isdisjoint(set(holdout[ID_COL]))  # nobody in both parts


def test_split_is_stratified(fake_split) -> None:
    _, train, holdout = fake_split
    assert train[TARGET].mean() == pytest.approx(holdout[TARGET].mean(), abs=0.005)


def test_split_is_reproducible_and_saved(fake_split) -> None:
    _, train, _ = fake_split
    train2, _ = data.make_split()  # run the split a second time
    assert train[ID_COL].tolist() == train2[ID_COL].tolist()  # same seed -> same split
    assert len(data.load_train()) == len(train)  # saved file matches
