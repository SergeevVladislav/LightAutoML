"""Multilabel target validation and encoding."""

import numpy as np
import pandas as pd
import pytest

from lightautoml.reader.base import PandasToPandasReader
from lightautoml.tasks import Task


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_string_targets_are_encoded_without_mutating_input(dtype):
    data = pd.DataFrame(
        {
            "feature": np.arange(12),
            "a": pd.Series(["yes", "no"] * 6, dtype=dtype),
            "b": pd.Series(["off", "on", "off"] * 4, dtype=dtype),
        }
    )
    original = data.copy(deep=True)
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    train = reader.fit_read(data, roles={"target": ["b", "a"]})
    valid = reader.read(data, add_array_attrs=True)
    assert list(train.target.columns) == ["b", "a"]
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in train.target.dtypes)
    np.testing.assert_array_equal(train.target, valid.target)
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("values", [["a", "b", "c"] * 4, [2, 3, 4] * 4, ["only"] * 12, ["a", "b", None] * 4])
def test_invalid_multilabel_targets_are_rejected(values):
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    with pytest.raises(AssertionError):
        reader.fit_read(pd.DataFrame({"x": np.arange(12), "target": values}), roles={"target": "target"})


@pytest.mark.parametrize("dtype", ["string", "category"])
def test_validation_labels_use_fitted_mapping(dtype):
    train = pd.DataFrame({"x": np.arange(12), "a": ["no", "yes"] * 6, "b": ["off", "on"] * 6}, dtype=object)
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    reader.fit_read(train, roles={"target": ["a", "b"]})
    valid = pd.DataFrame(
        {"x": [5, 6], "a": pd.Series(["yes", "no"], dtype=dtype), "b": pd.Series(["off", "on"], dtype=dtype)}
    )
    valid.index = [17, 19]
    original = valid.copy(deep=True)
    result = reader.read(valid, add_array_attrs=True)
    np.testing.assert_array_equal(result.target, [[1, 0], [0, 1]])
    assert list(result.target.index) == [17, 19]
    pd.testing.assert_frame_equal(valid, original)


@pytest.mark.parametrize("values", [["no", "yes"], [0, 1]])
def test_multilabel_counts_observed_categories_only(values):
    data = pd.DataFrame({"x": np.arange(12), "y": pd.Categorical(values * 6, categories=values + ["unused"])})
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    train = reader.fit_read(data, roles={"target": "y"})
    valid = reader.read(data, add_array_attrs=True)
    for dataset in (train, valid):
        assert pd.api.types.is_numeric_dtype(dataset.target.y)
        np.testing.assert_array_equal(dataset.target.y, [0, 1] * 6)


def test_unused_label_does_not_make_a_constant_column_binary():
    data = pd.DataFrame({"x": np.arange(12), "y": pd.Categorical(["yes"] * 12, categories=["no", "yes"])})
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    with pytest.raises(AssertionError, match="exactly 2"):
        reader.fit_read(data, roles={"target": "y"})


@pytest.mark.parametrize("values,invalid", [([0, 1], 2), (["yes", "no"], "maybe"), (["yes", "no"], None)])
def test_multilabel_validation_rejects_unknown_or_missing_labels(values, invalid):
    data = pd.DataFrame({"x": np.arange(12), "y": values * 6})
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    reader.fit_read(data, roles={"target": "y"})
    with pytest.raises(ValueError, match="y"):
        reader.read(pd.DataFrame({"x": [5], "y": [invalid]}), add_array_attrs=True)


def test_encoded_numeric_multilabel_targets_keep_their_dtypes():
    data = pd.DataFrame({"x": np.arange(12), "y": np.array([0, 1] * 6, dtype=np.float32)})
    reader = PandasToPandasReader(Task("multilabel"), cv=2, advanced_roles=False)
    train = reader.fit_read(data, roles={"target": "y"})
    valid = reader.read(data, add_array_attrs=True)
    pd.testing.assert_frame_equal(train.target, data[["y"]])
    pd.testing.assert_frame_equal(valid.target, train.target)
