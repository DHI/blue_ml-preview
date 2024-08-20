import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from typing import Union, Optional, List

import statsmodels.api as sm
from sklearn.mixture import GaussianMixture

from darts import TimeSeries

from blue_ml.dataprocessing.utils import extract_parentheses


cmap = plt.get_cmap("tab20")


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
    data: Union[pd.DataFrame, TimeSeries],
    cluster_estimator: GaussianMixture,
    add_cluster_col: Optional[bool] = False,
) -> Union[pd.DataFrame, TimeSeries]:

    data_is_timeseries = isinstance(data, TimeSeries)
    if data_is_timeseries:
        data = data.pd_dataframe()

    cluster_labels = cluster_estimator.predict(data.values)

    new_columns = {}
    for col in data.columns:
        for category in np.unique(cluster_labels):
            new_col_name = f"{col}_{category}"
            new_columns[new_col_name] = data[col].where(cluster_labels == category, 0)

    df_with_split_columns = pd.DataFrame(new_columns)

    if add_cluster_col:
        data["cluster"] = cluster_labels

    if data_is_timeseries:
        return TimeSeries.from_dataframe(df_with_split_columns)
    else:
        return df_with_split_columns


def plot_scatter_by_variable(
    df_lores: pd.DataFrame,
    df_hires: pd.DataFrame,
    cluster_labels: List,
    highlight_variable: Optional[str] = None,
):

    fig, axes = plt.subplots(3, 7, figsize=(16, 8))

    background_colors = [sns.desaturate(cmap(k), 0.7) for k in cluster_labels]

    n_smooth_points = 100

    shared_columns = list(set(df_hires.columns).intersection(set(df_lores.columns)))
    shared_columns.sort()

    n_variables = len(shared_columns)
    n_cols = 7
    n_rows = n_variables // n_cols

    col_coords, row_coords = np.meshgrid(np.arange(0, n_cols), np.arange(0, n_rows))
    row_coords_ = row_coords.flatten()
    col_coords_ = col_coords.flatten()

    i = 0
    for c, r in zip(col_coords_, row_coords_):
        cn = shared_columns[i]
        hires_y = df_hires[cn].values
        lores_x = df_lores[cn].values

        axes[r][c].axline((0, 0), (1, 1), c="grey", zorder=-1)
        axes[r][c].scatter(lores_x, hires_y, alpha=0.2, c=background_colors, s=5)

        for cluster in np.unique(cluster_labels):
            idx = np.where(cluster_labels == cluster)

            qs = np.quantile(lores_x[idx], q=(0.025, 0.975))
            x_loess = np.linspace(qs[0], qs[1], n_smooth_points)
            y_loess = sm.nonparametric.lowess(
                hires_y[idx], lores_x[idx], frac=1, xvals=x_loess
            )

            axes[r][c].plot(x_loess, y_loess, c=cmap(cluster), linewidth=2)

        if cn == highlight_variable:
            for axis in ["top", "bottom", "left", "right"]:
                axes[r][c].spines[axis].set_linewidth(1.5)

        axes[r][c].set_title(extract_parentheses(cn)[0])

        all_points = np.append(lores_x, hires_y)
        axes[r][c].set_xlim(all_points.min(), all_points.max())
        axes[r][c].set_ylim(all_points.min(), all_points.max())

        if r == 2:
            axes[r][c].set_xlabel("Low resolution")
        if c == 0:
            axes[r][c].set_ylabel("High resolution")

        i += 1

    plt.tight_layout()
    plt.show()


def plot_timeseries(df: pd.DataFrame, variable: str, cluster_labels: List):
    fig, ax = plt.subplots(1, 1, figsize=(20, 4))

    background_colors = [sns.desaturate(cmap(k), 0.7) for k in cluster_labels]

    ax.scatter(df.index, df[variable].values, c=background_colors, s=3)
    ax.axhline(y=0, c="lightgrey", zorder=-1)
    ax.set_xlim(df.index.min(), df.index.max())

    plt.tight_layout()
    plt.show()


def plot_variable_comparison_by_cluster(
    df_lores: pd.DataFrame, df_hires: pd.DataFrame, variable: str, cluster_labels: List
):

    unique_clusters = np.unique(cluster_labels)
    n_clusters = len(unique_clusters)
    max_n_cols = 7

    n_cols = int(min(n_clusters, max_n_cols))
    n_rows = int(np.ceil(n_clusters / max_n_cols))

    col_coords, row_coords = np.meshgrid(np.arange(0, n_cols), np.arange(0, n_rows))
    row_coords_ = row_coords.flatten()
    col_coords_ = col_coords.flatten()

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(20, int(4 * n_rows)), sharex=True, sharey=True
    )

    background_colors = [sns.desaturate(cmap(k), 0.7) for k in cluster_labels]

    i = 0
    for c, r in zip(col_coords_, row_coords_):
        if i < n_clusters:
            cluster = unique_clusters[i]

            if n_rows > 1:
                ax_ = axes[r][c]
            else:
                ax_ = axes[i]

            # for i, cluster in enumerate(np.unique(cluster_labels)):
            (idxs,) = np.where(cluster_labels == cluster)

            lores_h_m0 = df_lores.iloc[idxs, :][variable]
            hires_h_m0 = df_hires.iloc[idxs, :][variable]

            res = sm.OLS(
                hires_h_m0, np.array([np.ones(len(idxs)), lores_h_m0]).T, hasconst=False
            ).fit()
            intercept, slope = res.params
            colors_i = np.array(background_colors)[idxs]
            ax_.scatter(lores_h_m0, hires_h_m0, c=colors_i, s=4, alpha=0.2)
            ax_.axline(xy1=(0, intercept), slope=slope, c="black", zorder=0)
            ax_.axline((0, 0), (1, 1), c="lightgrey", zorder=-1)

            ax_.annotate(
                f"Intercept: {round(intercept, 2)}\n Slope: {round(slope, 2)}",
                xy=(0.05, 0.8),
                xycoords="axes fraction",
                fontsize=12,
            )

            ax_.set_xlim(0, 5)
            ax_.set_ylim(0, 5)

            i += 1

    plt.tight_layout()
    plt.show()
