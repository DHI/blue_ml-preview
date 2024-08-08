import os
import re

import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

from typing import List, Literal, Optional, Union

from blue_ml.dataprocessing.mood_data import MoodData
from blue_ml.dataprocessing.variables import variable_dictionary


def is_global(fn: str) -> bool:
    return "global" in fn.lower()


def make_alias(fn: str) -> str:
    alias = fn[:20]
    if alias[-1] == "_":
        alias = alias[:-1]
    return alias


def compile_dfs0_dataset(datapath: os.PathLike) -> xr.Dataset:

    filenames = [fn for fn in os.listdir(datapath) if fn[-4:] == "dfs0"]

    mood_datasets = []
    for filename in filenames:
        alias = make_alias(filename)
        is_local = not is_global(filename)
        mdi = MoodData(
            filename=filename, filedir=datapath, alias=alias, is_local=is_local
        )
        mdi.read()
        mood_datasets.append(mdi)

    mood_dataarrays = xr.align(
        *[mdi.data_as_array() for mdi in mood_datasets],
        join="inner",
        exclude="variable",
    )

    compiled_ds = xr.combine_by_coords(list(mood_dataarrays))

    for md in mood_datasets:
        compiled_ds[md.alias].attrs["coords"] = md.coords
        compiled_ds[md.alias].attrs["is_local"] = md.is_local

    return compiled_ds


def select_variable_names(**kwargs) -> List[str]:
    """Select variables from ds based on predefined variable categories defined in variable_dictionary.
    Accepts kwargs {"scope", "magnitude", "source", "feature"} of type ModelScope, Magnitude or WindSource, WaveFeature. See variables.py for more info.

    Returns
    -------
    List[str]
        List of variables matching the passed criteria
    """
    return [
        varname
        for varname, vardict in variable_dictionary.items()
        if all(
            (
                vardict[arg] == value
                if not isinstance(value, list)
                else vardict[arg] in value
            )
            for arg, value in kwargs.items()
        )
    ]


def select_from_dataset(
    ds: xr.Dataset,
    scale: Literal["local", "global", "all"] = "all",
    models: Optional[Union[str, List[str]]] = None,
    tslice: Optional[slice] = None,
    **kwargs,
) -> xr.Dataset:
    """Select variables from ds based on predefined variable categories defined in variable_dictionary.
    Accepts kwargs {"scope", "magnitude", "source", "feature"} of type ModelScope, Magnitude or WindSource, WaveFeature. See variables.py for more info.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset compiled from dfs0 files from MOOD
    tslice : slice, optional
        Time slice to filter data, by default None

    Returns
    -------
    xr.Dataset
        Subset of the original dataset containing variables matching the passed criteria
    """

    def is_all_nan(da) -> bool:
        return da.isnull().all()

    if len(kwargs) > 0:
        assert set(kwargs.keys()).issubset({"scope", "magnitude", "source", "feature"})

    variable_names = select_variable_names(**kwargs)

    newds = ds.sel(variable=variable_names)
    vars_to_drop = [var for var in newds.data_vars if is_all_nan(newds[var])]

    newds = newds.drop_vars(vars_to_drop)
    if scale == "local":
        global_vars = [var for var in newds.keys() if not newds[var].attrs["is_local"]]
        newds = newds.drop_vars(global_vars).copy()
    elif scale == "global":
        local_vars = [var for var in newds.keys() if newds[var].attrs["is_local"]]
        newds = newds.drop_vars(local_vars).copy()

    if models:
        if isinstance(models, str):
            models = [models]
        newds = newds[models].copy()

    if tslice:
        newds = newds.sel(time=tslice).copy()
    return newds.dropna(dim="variable", how="all")


def write_dataset_as_dataframe(
    ds: xr.Dataset, short_varname: bool = False
) -> pd.DataFrame:
    df = (
        ds.to_dataframe()
        .reorder_levels(["variable", "time"])
        .reset_index(level=0)
        .pivot(columns="variable")
    )
    if short_varname:
        df.columns = pd.MultiIndex.from_tuples(
            [
                (model_alias, create_column_shorthand(variable_name))
                for model_alias, variable_name in df.columns
            ]
        )

    df.columns.names = ["model", "variable"]

    return df.dropna(axis=1, how="all")


def create_column_shorthand(text: str) -> str:
    # Use regex to find all substrings within parentheses and following optional characters
    pattern = r"\((.*?)\)(\w*)"
    matches = re.findall(pattern, text)
    substring = ["".join(match) for match in matches][0]
    return substring.replace("{", "").replace("}", "")


def plot_variables_by_model(df: pd.DataFrame):

    models, variables = df.columns.levels

    fig, axes = plt.subplots(
        len(variables), 1, sharex=True, figsize=(15, 3 * len(variables))
    )
    for i, vn in enumerate(variables):
        df.reorder_levels(["variable", "model"], axis=1)[vn].plot(ax=axes[i])
    plt.tight_layout()
