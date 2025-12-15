import warnings
import pytest
import numpy as np
import pandas as pd
from blue_ml import Timeseries
from blue_ml.timeseries.timeseries import TimeseriesData, TimeseriesItem


def test_as_xarray_with_misaligned_time_indices_no_warning():
    """Test that as_xarray does not raise FutureWarning with misaligned time indices."""
    # Create features with one time range
    features_time = pd.date_range(start="2020-01-01", periods=10, freq="D")
    features_df = pd.DataFrame(
        {"a": np.random.randn(10), "b": np.random.randn(10)},
        index=features_time
    )

    # Create targets with a different (overlapping but not identical) time range
    targets_time = pd.date_range(start="2020-01-03", periods=10, freq="D")
    targets_df = pd.DataFrame(
        {"z": np.random.randn(10)},
        index=targets_time
    )

    ts = Timeseries(features=features_df, targets=targets_df)

    # Ensure no FutureWarning is raised about xr.merge join parameter
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ds = ts.as_xarray()

    # Verify the result is valid
    assert "a" in ds.data_vars
    assert "b" in ds.data_vars
    assert "z" in ds.data_vars
    # With outer join, we should have all unique timestamps
    assert len(ds.time) == 12  # 10 + 10 - 8 overlapping = 12


def test_init_from_data_and_names(simple_dataset):
    ts = Timeseries(
        simple_dataset,
        features=["a", "b"],
        targets=["z"],
    )
    assert set(ts.features.names) == {"a", "b"}
    assert ts.n_time == 10
    assert ts.attrs == {}


def test_init_from_data_with_attrs(other_dataset_with_attrs):
    ts = Timeseries(
        other_dataset_with_attrs,
        features={"var_attr": "attr_value"},
        targets=["f"],
    )
    assert set(ts.features.names) == {"e"}
    assert ts.n_time == 10
    assert ts.attrs == {"e": {"var_attr": "attr_value"}}


def test_faulty_timeseries_init(simple_dataset, other_df):
    with pytest.raises(ValueError) as e_info:
        Timeseries(
            simple_dataset,
            features=["a", "b"],
            targets=other_df,
        )
    assert "initialized in two ways" in str(e_info)


def test_init_from_features_and_targets(simple_df, other_df):
    ts = Timeseries(features=simple_df, targets=other_df)
    assert set(ts.names) == {"a", "b", "c", "e", "f"}


def test_init_with_data_without_time_coord(dataset_without_time):
    with pytest.raises(ValueError) as e_info:
        Timeseries(dataset_without_time, features=["a"], targets=["b"])
    assert "dimension is missing" in str(e_info)


def test_init_from_features_and_targets_as_df(single_column_df, simple_df):
    ts = Timeseries(features=simple_df, targets=single_column_df)
    assert ts["a"].values[0] == simple_df["a"].values[0]


def test_init_from_features_as_mikeio_dataset(simple_df, single_column_df):
    import mikeio

    # Create a mikeio.Dataset from numpy arrays with time index
    time = simple_df.index
    data_a = simple_df["a"].values
    data_b = simple_df["b"].values
    data_c = simple_df["c"].values

    mio_dataset = mikeio.Dataset.from_numpy(
        data=[data_a, data_b, data_c],
        time=time,
        items=[
            mikeio.ItemInfo("a"),
            mikeio.ItemInfo("b"),
            mikeio.ItemInfo("c"),
        ],
    )

    ts = Timeseries(features=mio_dataset, targets=single_column_df)
    assert set(ts.features.names) == {"a", "b", "c"}
    assert set(ts.targets.names) == {"z"}
    assert ts.n_time == 10
    assert np.allclose(ts["a"].values, data_a)
    assert np.allclose(ts["b"].values, data_b)
    assert np.allclose(ts["c"].values, data_c)


def test_init_from_features_and_targets_as_ds(dataset_10x3, dataset_10x1):
    ts = Timeseries(features=dataset_10x3, targets=dataset_10x1)
    assert ts.features.to_dataset().equals(dataset_10x3)
    assert ts.targets.to_dataset().equals(dataset_10x1)
    assert set(ts.features.names) == {"a", "b", "c"}
    assert set(ts.targets.names) == {"z"}
    assert ts.attrs == {}
    assert set(ts.names) == {"a", "b", "c", "z"}


@pytest.mark.parametrize(
    "features_data,targets_data",
    [("dataset_10x3", "single_column_df"), ("simple_df", "dataset_10x1")],
)
def test_init_from_features_and_targets_as_mix(features_data, targets_data, request):
    features = request.getfixturevalue(features_data)
    targets = request.getfixturevalue(targets_data)
    ts = Timeseries(features=features, targets=targets)
    assert set(ts.features.names) == {"a", "b", "c"}
    assert set(ts.targets.names) == {"z"}
    assert ts.attrs == {}
    assert set(ts.names) == {"a", "b", "c", "z"}
    assert ts.n_time == 10


def test_timeseries_component_types(simple_timeseries):
    assert isinstance(simple_timeseries["a"], TimeseriesItem)
    assert isinstance(simple_timeseries.features, TimeseriesData)
    assert isinstance(simple_timeseries.targets, TimeseriesData)


@pytest.mark.parametrize(
    "fixture_name,names",
    [
        ("arbitrary_unnamed_pd_series", "d"),
        ("arbitrary_named_pd_series", None),
    ],
)
def test_add_feature_from_series(simple_timeseries, fixture_name, names, request):
    data = request.getfixturevalue(fixture_name)
    simple_timeseries.add_features(data, names=names)
    assert "d" in simple_timeseries.features.names
    assert all(data.values == simple_timeseries["d"].values)


def test_add_features_redundant_name_warning(
    simple_timeseries, arbitrary_named_pd_series
):
    with pytest.warns(UserWarning) as record:
        simple_timeseries.add_features(arbitrary_named_pd_series, names="j")

    assert len(record) == 1
    assert "argument will be ignored" in str(record[0].message)


def test_add_target_from_dataframe(simple_timeseries, other_single_col_df):
    simple_timeseries.add_targets(other_single_col_df)
    assert set(simple_timeseries.targets.names) == {"z", "x"}
    assert all(simple_timeseries["x"].values == other_single_col_df["x"].values)
    assert all(simple_timeseries.targets["x"].values == simple_timeseries["x"].values)


def test_add_target_with_wildcard_attrs(wildcard_df, other_df, wildcard_attributes):
    timeseries = Timeseries(
        features=wildcard_df,
        targets=other_df,
        item_attrs=wildcard_attributes,
    )

    assert timeseries.attrs == {
        "a_1": {"k_test": "value_1", "q_test": "value_2"},
        "a_2": {"k_test": "value_1", "q_test": "value_2"},
        "b_1": {"q_test": "value_2"},
        "e": {"q_test": "value_2"},
        "f": {"q_test": "value_2"},
    }


def test_add_feature_from_dataframe(simple_timeseries, other_df):
    simple_timeseries.add_features(other_df)
    assert set(simple_timeseries.features.names) == {"a", "b", "c", "e", "f"}
    assert all(other_df["e"].values == simple_timeseries["e"].values)
    assert all(other_df["f"].values == simple_timeseries["f"].values)
    assert all(other_df["e"].values == simple_timeseries.features["e"].values)
    assert all(other_df["f"].values == simple_timeseries.features["f"].values)


def test_add_features_from_dataset(simple_timeseries, other_dataset_with_attrs):
    simple_timeseries.add_features(other_dataset_with_attrs)
    assert set(simple_timeseries.features.names) == {"a", "b", "c", "e", "f"}
    assert all(simple_timeseries["f"].values == other_dataset_with_attrs["f"].values)
    assert all(
        simple_timeseries.features["f"].values == other_dataset_with_attrs["f"].values
    )
    assert simple_timeseries.features.attrs == {"e": {"var_attr": "attr_value"}}
    assert simple_timeseries.attrs == {"e": {"var_attr": "attr_value"}}


def test_add_feature_with_existing_name(simple_timeseries, simple_df):
    with pytest.raises(ValueError) as e_info:
        ts = simple_timeseries.add_features(simple_df[["a"]])  # noqa: F841
    assert "overwrite" in str(e_info)


def test_add_long_feature(simple_timeseries, long_single_col_df):
    long_single_col_df.rename(columns={"z": "long_item"}, inplace=True)
    simple_timeseries.add_features(
        long_single_col_df,
    )
    assert len(simple_timeseries) == len(long_single_col_df)


# TODO: remove/improve test
@pytest.mark.skip()
def test_add_short_feature(simple_timeseries, other_df):
    simple_timeseries.add_features(
        other_df[:-1],
    )
    assert len(simple_timeseries) == len(other_df[:-1])


def test_overwrite_existing_feature(simple_timeseries, other_df):
    other_df.rename(columns={"e": "a"}, inplace=True)
    simple_timeseries.add_features(other_df[["a"]], overwrite=True)
    assert all(simple_timeseries["a"].values == other_df["a"].values)


def test_overwrite_existing_feature_as_target(simple_timeseries, other_df):
    other_df.rename(columns={"e": "a"}, inplace=True)
    with pytest.raises(ValueError):
        simple_timeseries.add_targets(other_df[["a"]], overwrite=True)


def test_rename_feature(simple_timeseries):
    renamed_timeseries = simple_timeseries.rename({"a": "new_name"})
    assert renamed_timeseries.features.names == ["new_name", "b", "c"]
    assert "a" not in renamed_timeseries.features.names
    assert "a" not in renamed_timeseries.names
    assert (
        simple_timeseries.features.names + simple_timeseries.targets.names
        == simple_timeseries.names
    )


def test_item_name_ordering(simple_timeseries, simple_feature_names):
    assert simple_timeseries.features.names == simple_feature_names
    assert (
        simple_timeseries.features.to_dataframe().columns.to_list()
        == simple_feature_names
    )


def test_drop_item(simple_timeseries):
    simple_timeseries = simple_timeseries.drop("b")
    assert "b" not in simple_timeseries.names


def test_drop_all_targets(simple_timeseries):
    assert set(simple_timeseries.targets.names) == {"z"}
    with pytest.raises(ValueError):
        simple_timeseries.drop("z")


def test_dropna(simple_timeseries_with_nans):
    simple_timeseries_with_nans = simple_timeseries_with_nans.dropna()
    assert simple_timeseries_with_nans.shape == (7, 4)
    assert simple_timeseries_with_nans.features.shape == (7, 3)
    assert simple_timeseries_with_nans.targets.shape == (7, 1)


def test_contains_item(simple_timeseries):
    assert simple_timeseries.contains_item("a", item_class="feature")
    assert simple_timeseries.contains_item("z", item_class="target")
    assert not simple_timeseries.contains_item("z", item_class="feature")
    assert not simple_timeseries.contains_item("q", item_class="target")


def test_set_attrs_by_item(simple_timeseries, simple_attributes):
    simple_timeseries.set_item_attrs(simple_attributes)
    assert simple_timeseries.attrs == {
        "a": {"k_test": "value_1"},
        "b": {"k_test": "value_2"},
    }


@pytest.mark.parametrize(
    "argname", ["simple_timeseries", "simple_timeseries_with_attrs"]
)
def test_pass_new_attrs(argname, request):
    ts = request.getfixturevalue(argname)
    original_attrs = ts.attrs.copy()
    da = ts["b"]._ds.copy()

    da.name = "k"
    da.attrs = {"name": "test_var", "units": "meter"}
    ts.add_features(da, attrs={"k": {"foo": "bar"}})

    assert ts["k"].attrs == {"foo": "bar", "name": "test_var", "units": "meter"}

    original_attrs.update({"k": {"foo": "bar", "name": "test_var", "units": "meter"}})
    assert ts.attrs == original_attrs


def test_init_ts_from_index_and_values(time_index, ndarray_10x3):
    ts = Timeseries.from_index_and_values(
        ndarray_10x3, time_index, target_names="c", column_names=["a", "b", "c"]
    )
    assert set(ts.names) == {"a", "b", "c"}
    assert set(ts.features.names) == {"a", "b"}
    assert set(ts.targets.names) == {"c"}


def test_init_ts_from_dataframe(simple_df):
    ts = Timeseries.from_dataframe(
        simple_df,
        target_names="c",
    )
    assert set(ts.names) == {"a", "b", "c"}
    assert set(ts.features.names) == {"a", "b"}
    assert set(ts.targets.names) == {"c"}


def test_write_read(tmpdir, simple_timeseries_with_attrs):
    filepath = str(tmpdir.mkdir("sub").join("test_write_read.nc"))
    simple_timeseries_with_attrs.write(filepath)
    ts_read = Timeseries.read(filepath)
    assert ts_read.as_xarray().equals(simple_timeseries_with_attrs.as_xarray())


def test_shape(simple_timeseries):
    assert simple_timeseries.shape == (10, 4)
    assert simple_timeseries.features.shape == (10, 3)
    assert simple_timeseries.targets.shape == (10, 1)


@pytest.mark.parametrize("other", [1, 3.5])
def test_setitem_with_scalar(simple_timeseries, other):
    simple_timeseries["a"] = other

    assert np.allclose(
        simple_timeseries["a"].values, np.repeat(other, simple_timeseries.n_time)
    )


def test_setitem_with_vector(simple_timeseries):
    arbitrary_vector = np.random.random(10)
    simple_timeseries["a"] = arbitrary_vector

    assert np.allclose(simple_timeseries["a"].values, arbitrary_vector)


class TestMathOperations:
    def test_addition(self, timeseries_of_integers):
        result = timeseries_of_integers["a"] + timeseries_of_integers["b"]
        expected_result = np.array([4, 3, 7, 2, 6, 4])
        assert np.all(result.values == expected_result)

    def test_subtraction(self, timeseries_of_integers):
        result = timeseries_of_integers["a"] - timeseries_of_integers["c"]
        expected_result = np.array([-6, -3, 3, 0, -2, 2])
        assert np.all(result.values == expected_result)

    def test_multiplication(self, timeseries_of_integers):
        result = timeseries_of_integers["b"] * timeseries_of_integers["c"]
        expected_result = np.array([21, 5, 4, 1, 15, 1])
        assert np.all(result.values == expected_result)

    def test_division(self, timeseries_of_integers):
        result = timeseries_of_integers["b"] / timeseries_of_integers["b"]
        expected_result = np.array([1, 1, 1, 1, 1, 1])
        assert np.all(result.values == expected_result)
