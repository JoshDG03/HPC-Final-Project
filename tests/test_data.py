import csv

import numpy as np
import pytest

from hpc.data import EXCLUDED, FEATURES, fit_preprocessing, read_split
from hpc.reference import labels, quality, transform


def test_training_parameters_are_independent_of_test_values():
    training = np.array([[1., 3., np.nan], [5., 3., np.inf], [np.nan, 3., -np.inf]])
    model = fit_preprocessing(training)
    before = {key: model[key].copy() for key in ("median", "mean", "scale")}
    assert model["median"].tolist() == [3., 3., 0.]
    assert model["scale"][1:].tolist() == [1., 1.]
    assert model["entirely_missing_training"] == [False, False, True]
    for test in (np.zeros((7, 3)), np.full((1, 3), np.nan), np.full((3, 3), 1e30)):
        assert np.isfinite(transform(test, model)).all()
        for key in before:
            np.testing.assert_array_equal(before[key], model[key])


def test_csv_feature_order_and_label_exclusion(tmp_path):
    header = list(reversed(list(FEATURES) + list(EXCLUDED)))
    path = tmp_path / "fixture.csv"
    values = {name: str(i + 1) for i, name in enumerate(FEATURES)}
    values.update({name: "ignored" for name in EXCLUDED})
    values["label"] = "1"

    def write(names):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(names)
            writer.writerow([values[name] for name in names])

    write(header)
    raw, y, _ = read_split(path)
    np.testing.assert_array_equal(raw[0], np.arange(1, len(FEATURES) + 1))
    assert y.tolist() == [1]
    assert set(FEATURES).isdisjoint(EXCLUDED)
    values["label"] = "2"
    write(header)
    with pytest.raises(ValueError, match="label"):
        read_split(path)
    write(header[1:])
    with pytest.raises(ValueError, match="missing"):
        read_split(path)


def test_threshold_and_empty_quality_denominators():
    assert labels([0., .5, 1.]).tolist() == [0, 1, 1]
    result = quality(np.zeros(3, dtype=int), np.zeros(3, dtype=int))
    assert result["tn"] == 3
    assert result["precision"] == result["recall"] == result["f1"] == result["false_positive_rate"] == 0
