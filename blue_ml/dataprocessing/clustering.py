import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from typing import Union

from darts import TimeSeries


def fit_cluster_estimator(
    X: Union[np.array, pd.DataFrame, TimeSeries], max_n_clusters: int = 10, **kwargs
) -> GaussianMixture:

    if isinstance(X, pd.DataFrame):
        X = X.values
    elif isinstance(X, TimeSeries):
        X = X.values()

    aic_results = []
    n_cluster_options = range(2, max_n_clusters)
    for n_clusters in n_cluster_options:
        aic_results.append(
            GaussianMixture(n_components=n_clusters, **kwargs).fit(X).aic(X)
        )

    idx_best_results = np.argmin(aic_results)
    n_clusters = list(n_cluster_options)[idx_best_results]
    return GaussianMixture(n_components=n_clusters, **kwargs).fit(X)


def split_columns_by_category(
    data: Union[pd.DataFrame, TimeSeries], cluster_estimator: GaussianMixture
) -> Union[pd.DataFrame, TimeSeries]:

    data_is_timeseries = isinstance(data, TimeSeries)
    if data_is_timeseries:
        data = data.pd_dataframe()

    cluster_labels = cluster_estimator.predict(data.values)

    new_columns = {}
    for col in data.columns:
        for category in np.unique(cluster_estimator):
            new_col_name = f"{col}_{category}"
            new_columns[new_col_name] = data[col].where(cluster_labels == category, 0)

    df_with_split_columns = pd.DataFrame(new_columns)
    if data_is_timeseries:
        return TimeSeries.from_dataframe(df_with_split_columns)
    else:
        return df_with_split_columns
