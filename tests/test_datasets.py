from blue_ml import Timeseries, datasets


def test_datasets_available_contains_europlatform2():
    names = datasets.available()
    assert "Europlatform2" in names


def test_datasets_load_named_dataset():
    ts = datasets.load("Europlatform2")
    assert isinstance(ts, Timeseries)
    assert ts.n_time > 0


def test_datasets_load_named_dataset_case_insensitive():
    ts = datasets.load("europlatform2")
    assert isinstance(ts, Timeseries)
    assert ts.n_time > 0


def test_datasets_dynamic_loader_function():
    ts = datasets.load_Europlatform2()
    assert isinstance(ts, Timeseries)
    assert ts.n_time > 0
