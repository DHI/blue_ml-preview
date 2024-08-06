import os
import xarray as xr

from blue_ml.dataprocessing.mood_data import MoodData
from blue_ml.dataprocessing.variables import variable_dictionary


def is_global(fn: str) -> bool:
    return "global" in fn.lower()


def make_alias(fn: str) -> str:
    alias = fn[:20]
    if alias[-1] == "_":
        alias = alias[:-1]
    return alias


def compile_dfs0_dataset(datapath):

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
    return xr.combine_by_coords(list(mood_dataarrays))


def get_variable_from_dataset(
    ds: xr.Dataset, variable_names: str, tslice: slice = None
) -> xr.Dataset:

    def is_all_nan(da):
        return da.isnull().all()

    newds = ds.sel(variable=variable_names)
    vars_to_drop = [var for var in newds.data_vars if is_all_nan(newds[var])]

    newds = newds.drop_vars(vars_to_drop)
    if tslice:
        newds = newds.sel(time=tslice)
    return newds


def select_variable_names(**kwargs):
    """
    Select variables from variable_dict based on predefined variable categories.
    Any of the kwargs should contain an element of type ModelScope, Magnitude or WindSource, WaveFeature.
    See variables.py for more info.

    Args:
        **kwargs: Currently accepting "scope", "magnitude", "source", "feature"

    Returns:
        list: A list of variable names that match all specified criteria.

    """
    return [
        varname
        for varname, vardict in variable_dictionary.items()
        if all(vardict[arg] == value for arg, value in kwargs.items())
    ]
