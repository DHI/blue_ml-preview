import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from itertools import product
from typing import Union, Optional, List, Literal

from sklearn.mixture import GaussianMixture

from darts import TimeSeries

from blue_ml.dataprocessing.utils import extract_parentheses
from blue_ml.machinelearning.utils import get_lm_params


cmap = plt.get_cmap("tab20")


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

    ax.scatter(df.index, df[variable].values, c=background_colors, s=10)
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

            intercept, slope = get_lm_params(lores_h_m0, hires_h_m0)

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


def plot_variable_trend_by_cluster(
    df_lores: pd.DataFrame, df_hires: pd.DataFrame, variable: str, cluster_labels: List
):

    def group_consecutive(lst):

        grouped = [[lst[0]]]

        for num in lst[1:]:
            if num == grouped[-1][-1] + 1:
                grouped[-1].append(num)
            else:
                grouped.append([num])

        return grouped

    unique_clusters = np.unique(cluster_labels)
    n_clusters = len(unique_clusters)
    max_n_cols = 7

    n_cols = int(min(n_clusters, max_n_cols))
    n_rows = int(np.ceil(n_clusters / max_n_cols))

    col_coords, row_coords = np.meshgrid(np.arange(0, n_cols), np.arange(0, n_rows))
    row_coords_ = row_coords.flatten()
    col_coords_ = col_coords.flatten()

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(20, int(3.5 * n_rows)),
        sharex=True,
    )

    i = 0
    for c, r in zip(col_coords_, row_coords_):
        color_i = cmap(i)
        if i < n_clusters:
            cluster = unique_clusters[i]

            if n_rows > 1:
                ax_ = axes[r][c]
            else:
                ax_ = axes[i]

            # for i, cluster in enumerate(np.unique(cluster_labels)):
            (idxs,) = np.where(cluster_labels == cluster)
            grouped_idxs = group_consecutive(idxs)

            relative_indices = []
            lores_values = []
            hires_values = []
            for chunk in grouped_idxs:
                lores_variable_chunk = df_lores.iloc[chunk, :][variable]
                hires_variable_chunk = df_hires.iloc[chunk, :][variable]

                relative_indices.extend(list(range(0, len(chunk))))
                lores_values.extend(lores_variable_chunk.values)
                hires_values.extend(hires_variable_chunk.values)

            plot_data = pd.DataFrame(
                {
                    "relative_index": relative_indices,
                    "lores_value": lores_values,
                    "hires_value": hires_values,
                }
            )
            sns.regplot(
                data=plot_data,
                x="relative_index",
                y="lores_value",
                lowess=True,
                ax=ax_,
                scatter_kws=dict(
                    alpha=0.05, marker=".", color=sns.desaturate(color_i, 0.3)
                ),
                line_kws=dict(linewidth=3, color=color_i),
            )
            sns.regplot(
                data=plot_data,
                x="relative_index",
                y="hires_value",
                lowess=True,
                ax=ax_,
                scatter_kws=dict(
                    alpha=0.05, marker=".", color=sns.desaturate(color_i, 0.3)
                ),
                line_kws=dict(linewidth=3, linestyle="dashed", color=color_i),
            )

            ax_.set_xlabel("Hours")
            ax_.set_ylabel(variable)
            i += 1

    plt.tight_layout()
    plt.show()


class ClusteringTransformer:
    def __init__(
        self,
        data: Union[pd.DataFrame, TimeSeries],
        transformation: Optional[Literal["split", "onehot"]] = "split",
        cluster_by: Optional[List] = None,
        min_n_clusters: Optional[int] = 2,
        max_n_clusters: Optional[int] = 10,
        cluster_kwargs: Optional[dict] = {},
    ):

        if isinstance(data, TimeSeries):
            data = data.pd_dataframe()

        self._clustering_method = transformation
        if cluster_by:
            data = data[cluster_by].copy()

        self.estimator = self.fit_cluster_estimator(
            data=data,
            min_n_clusters=min_n_clusters,
            max_n_clusters=max_n_clusters,
            **cluster_kwargs,
        )

    def fit_cluster_estimator(
        self,
        data: Union[pd.DataFrame, TimeSeries],
        min_n_clusters: int,
        max_n_clusters: int,
        **kwargs,
    ) -> GaussianMixture:

        data = self._assert_data_format(data)
        self._necessary_cols = set(data.columns)

        aic_results = []
        n_cluster_options = range(min_n_clusters, max_n_clusters + 1)
        for n_clusters in n_cluster_options:
            estimator = GaussianMixture(n_components=n_clusters, **kwargs)
            estimator.fit(data)
            aic_results.append(estimator.aic(data))

        idx_best_results = np.argmin(aic_results)
        n_clusters = list(n_cluster_options)[idx_best_results]

        final_estimator = GaussianMixture(n_components=n_clusters, **kwargs)
        return final_estimator.fit(data)

    def _validate_data(self, data: pd.DataFrame):
        data_columns = set(data.columns)
        assert (
            self._necessary_cols.intersection(data_columns) == self._necessary_cols
        ), "Necessary columns not found in data"

    @staticmethod
    def _assert_data_format(data: Union[pd.DataFrame, TimeSeries]) -> pd.DataFrame:
        assert isinstance(data, pd.DataFrame) or isinstance(
            data, TimeSeries
        ), "Invalid covariates type for clustering"
        if isinstance(data, TimeSeries):
            return data.pd_dataframe()
        else:
            return data.copy()

    def expand_data_with_clusters(
        self, data: Union[pd.DataFrame, TimeSeries]
    ) -> pd.DataFrame:

        data = self._assert_data_format(data)
        self._validate_data(data)

        if self._clustering_method == "split":
            return self._split_columns_by_category(data)
        elif self._clustering_method == "onehot":
            return self._add_onehot_regime_columns(data)

    def _add_onehot_regime_columns(self, data: pd.DataFrame) -> pd.DataFrame:

        regimes = self.estimator.predict(data)
        regimes_1h = pd.get_dummies(regimes).astype(int)
        regimes_1h.columns = [f"r{r}" for r in regimes_1h.columns]
        regimes_1h.index = data.index

        return data.merge(regimes_1h, left_index=True, right_index=True)

    def _split_columns_by_category(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:

        unique_regimes = list(range(self.estimator.n_components))
        regimes_in_data = self.estimator.predict(data)

        new_columns = {}
        for regime_label, column in product(unique_regimes, data.columns):
            new_col_name = f"{column}_{regime_label}"
            new_columns[new_col_name] = data[column].where(
                regimes_in_data == regime_label, 0
            )

        return pd.DataFrame(new_columns)
