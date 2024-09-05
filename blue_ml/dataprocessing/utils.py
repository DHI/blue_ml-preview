import os
import re
import warnings

import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from typing import List, Literal, Optional, Union, Callable, Dict

from darts import TimeSeries as DartsTimeSeries
from sklearn.decomposition import PCA

from blue_ml.dataprocessing.mood_data import MoodData
from blue_ml.dataprocessing.variables import variable_dictionary
from blue_ml.timeseries import Timeseries


def pickle_exists(filename: str, folder: str, format: Optional[str] = "pkl"):
    path_to_file = f"{folder}{filename}.{format}"
    return os.path.isfile(path_to_file)


def extract_parentheses(text):
    pattern = r"\((.*?)\)"
    # Use regex to find all text within parentheses
    return re.findall(pattern, text)


def is_global(fn: str) -> bool:
    return "global" in fn.lower()


def make_item_name(variable: str, source: str) -> str:
    return f"{variable} - {source}"


def get_values(
    array_like: Union[np.array, Timeseries, pd.Series, pd.DataFrame, DartsTimeSeries]
):
    if isinstance(array_like, pd.Series):
        return array_like.values
    elif isinstance(array_like, pd.DataFrame):
        return array_like.values
    elif isinstance(array_like, DartsTimeSeries):
        return array_like.values()
    elif isinstance(array_like, Timeseries):
        return array_like._ds.values
    else:
        return array_like


def compile_dfs0_dataset(
    datapath: os.PathLike,
    reference_model: str,
    target_variable: str,
    by: Literal["alias", "filename"] = "alias",
    make_alias: Optional[Callable] = None,
) -> DartsTimeSeries:

    def generate_renamer_dict(md: MoodData) -> Dict:
        original_names = md.data.names
        names_with_alias = [make_item_name(name, md.alias) for name in original_names]
        return {key: value for key, value in zip(original_names, names_with_alias)}

    # TODO: expand for multiple target variables
    if make_alias is None:

        def make_alias(x):
            return x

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

    # Find target
    if by == "alias":
        is_reference = [md.alias == reference_model for md in mood_datasets]
    elif by == "filename":
        is_reference = [md.filename == reference_model for md in mood_datasets]

    assert sum(is_reference) == 1, "There can only be one reference"
    idx_ref = np.where(is_reference)[0][0]
    ref_md = mood_datasets[idx_ref]
    global_mds = np.delete(mood_datasets, idx_ref)

    # We select only the target variable.
    # Also, we rename since Timeseries class will raise issues when variables have the same name
    ref_md.data = (
        ref_md.data[target_variable]
        ._to_dataset()
        .rename({target_variable: make_item_name(target_variable, ref_md.alias)})
    )

    renamer_dict = generate_renamer_dict(global_mds[0])
    ts0 = Timeseries(
        features=global_mds[0].data.rename(renamer_dict), targets=ref_md.data
    )
    for md in global_mds[1:]:
        renamer_dict = generate_renamer_dict(md)
        ts0.add_feature(md.data.rename(renamer_dict))

    return ts0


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

    # TODO: Check if the commented text is necessary
    # if len(kwargs) > 0:
    #     assert set(kwargs.keys()).issubset({"scope", "magnitude", "source", "feature"})

    # variable_names = select_variable_names(**kwargs)

    # newds = ds.sel(variable=variable_names)
    # vars_to_drop = [var for var in newds.data_vars if is_all_nan(newds[var])]

    # newds = newds.drop_vars(vars_to_drop)

    newds = ds.copy()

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
    matches = extract_parentheses(text)
    substring = ["".join(match) for match in matches][0]
    return substring.replace("{", "").replace("}", "")


def melt_and_create_filtering_columns(df: pd.DataFrame) -> pd.DataFrame:

    melted_data = (
        pd.DataFrame(df.unstack())
        .reset_index()
        .set_index("time")
        .rename(columns={0: "value"})
        .dropna()
    )
    melted_data["magnitude"] = melted_data["variable"].apply(
        lambda x: variable_dictionary[x]["magnitude"].name
    )

    return melted_data


def column_levels_map(df: pd.DataFrame, how: Literal["var2mod", "mod2var"] = "mod2var"):
    assert isinstance(df.columns, pd.MultiIndex), "Only valid for Multiindex Dataframes"
    if how == "var2mod":
        df = df.reorder_levels(order=["variable", "model"], axis=1).sort_index(axis=1)
    return {
        col: list(df[col].columns)
        for col in df.columns.get_level_values(level=0).unique()
    }


# TODO: find a way to prioritize the models in priority models (whenever a variable is found in two models)


def prune_variables(
    df: pd.DataFrame,
    priority_models: Optional[Union[str, List[str]]] = [],
    models_to_drop: List[str] = [],
) -> pd.DataFrame:
    """Selects the final variables to use during the modelling. Drops the model colum row.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with multiindex (model, variable)
    priority_models : Union[str, List[str]]
        How to prioritize in case of a variable present in multiple model. Importance decreases from left to right.

    models_to_drop : List[str], optional
        List of model names that can be ruled out initially, by default []

    Returns
    -------
    pd.DataFrame
        Data with one single level of columns containing the final variables to use

    Raises
    ------
        Warning to remember that there are models chosen by default if no further user input
    """

    if not isinstance(priority_models, list):
        priority_models = [priority_models]

    def choose_model(variable, models):
        assert len(models) > 0, "Empty list of models!"
        if len(models) == 1:
            chosen_model = models[0]
        else:
            chosen_models = [m for m in models if m in priority_models]
            if len(chosen_models) > 0:
                return chosen_models[0]
            else:
                chosen_model = models[0]
                warnings.warn(
                    f"Multiple available models found and none is prioritized. Choosing {chosen_model} for {variable}",
                    UserWarning,
                )
        return chosen_model

    df = df.copy()
    if len(models_to_drop) > 0:
        df.drop(columns=models_to_drop, inplace=True)

    models_by_variable = column_levels_map(df, how="var2mod")
    column_pairs = []
    for variable, models in models_by_variable.items():
        chosen_model = choose_model(variable, models)
        column_pairs.append((chosen_model, variable))

    return df[column_pairs]


def filter_important_variables_by_pca(
    X: Union[pd.DataFrame, DartsTimeSeries],
    n_pca_components: Optional[int] = 8,
    loading_threshold: Optional[float] = 0.05,
    verbose: Optional[bool] = False,
):

    if isinstance(X, DartsTimeSeries):
        X = X.pd_dataframe()

    pca = PCA(n_components=n_pca_components)
    pca.fit(X)

    if verbose:
        print("\n> PC explained variance ratio:")
        print(
            np.round(pca.explained_variance_ratio_, 3),
            np.round(np.sum(pca.explained_variance_ratio_), 3),
        )

    components = pd.DataFrame(pca.components_, columns=X.columns)

    # Next, I filter the components that have a loading lower than 0.05 (absolute)
    # in their principal component
    components.index = [f"PC{i}" for i in range(1, components.shape[0] + 1)]
    components.index.name = "pc"
    components.columns.name = "variable"

    da = xr.DataArray(components.T)
    da = da.where(np.abs(da) > loading_threshold, drop=True)
    return da.coords["variable"].values


def replace_short_sequences(
    regime_list: Union[List, np.ndarray], minimum_sequence_length: int = 1
) -> np.ndarray:
    """Given an array of integers which represent categories, it looks for sequences
    of integers that are shorter than minimum_sequence_length and fills such sequences
    with the value of the previous sequence.

    Parameters
    ----------
    regime_list : Union[List, np.ndarray]
        _description_
    minimum_sequence_length : int, optional
        _description_, by default 1

    Returns
    -------
    np.ndarray
        _description_
    """

    def evaluate_regime_label(current_regime, grouped_regimes):
        if len(current_regime) > minimum_sequence_length:
            grouped_regimes.append(current_regime)
        else:
            last_regime = grouped_regimes[-1][-1]
            grouped_regimes[-1].extend([last_regime] * len(current_regime))

        return grouped_regimes

    if isinstance(regime_list, np.ndarray):
        regime_list = list(regime_list)

    # 1) Defining first sublist
    start_first_regime = 0
    first_regime = regime_list[start_first_regime]
    start_next_regime = np.argwhere(np.array(regime_list) != first_regime)[0][0]
    first_sublist = regime_list[start_first_regime:start_next_regime]

    while len(first_sublist) <= minimum_sequence_length:
        start_first_regime = start_next_regime
        first_regime = regime_list[start_first_regime]
        start_next_regimes = np.argwhere(np.array(regime_list) != first_regime)
        start_next_regime = [
            snr for snr in start_next_regimes if snr[0] > start_first_regime
        ][0][0]
        first_sublist = regime_list[start_first_regime:start_next_regime]

    first_sublist = [first_regime] * start_first_regime + first_sublist

    regime_i = np.unique(first_sublist)
    assert len(regime_i) == 1, "More than one regime!!"

    grouped_regimes = [first_sublist]

    # 2) Fill rest of grouped regimes
    current_regime = [regime_list[start_next_regime]]
    for i, regime in enumerate(
        regime_list[start_next_regime + 1 :], start=start_next_regime + 1
    ):
        if regime == current_regime[-1]:
            current_regime.append(regime_list[i])
        else:
            grouped_regimes = evaluate_regime_label(current_regime, grouped_regimes)
            current_regime = [regime_list[i]]

    grouped_regimes = evaluate_regime_label(current_regime, grouped_regimes)

    return np.array(sum(grouped_regimes, []))  # flattening


# PLOTTING #####################################################################################


def plot_variables_by_model(df: pd.DataFrame):

    models, variables = df.columns.levels

    fig, axes = plt.subplots(
        len(variables), 1, sharex=True, figsize=(15, 3 * len(variables))
    )
    for i, vn in enumerate(variables):
        df.reorder_levels(["variable", "model"], axis=1)[vn].plot(ax=axes[i])
    plt.tight_layout()
