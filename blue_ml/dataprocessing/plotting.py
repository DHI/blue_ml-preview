import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import ccf

from blue_ml.dataprocessing.utils import smooth_curve

import seaborn as sns
from scipy.optimize import minimize_scalar


def plot_smooth_curve(results, ref_item_label):

    results = results.copy()

    models_to_compare = [col for col in results.columns if col != ref_item_label]
    for m in models_to_compare:
        results[f"residuals_{m}"] = results[ref_item_label].values - results[m].values

    melted_results = results[
        [ref_item_label] + [f"residuals_{m}" for m in models_to_compare]
    ].melt(id_vars=ref_item_label, value_name="residuals")

    g = sns.jointplot(
        data=melted_results,
        x=ref_item_label,
        y="residuals",
        hue="variable",
        joint_kws=dict(alpha=0.6, marker="."),
    )

    for m in models_to_compare:
        h_opt = minimize_scalar(
            smooth_curve,
            bounds=(0.2, 0.9),
            args=(results, ref_item_label, f"residuals_{m}"),
        )
        print(m, round(h_opt.x, 3))
        x_loess, y_loess = smooth_curve(
            h_opt.x, results, ref_item_label, f"residuals_{m}", is_opt=False, n=500
        )
        g.ax_joint.plot(x_loess, y_loess, lw=3)

    g.ax_joint.axhline(y=0, c="lightgrey", ls="dashed", zorder=-1)
    g.ax_joint.set_xlim(0, 5)

    g.ax_joint.grid(False)
    g.ax_marg_x.grid(False)
    g.ax_marg_y.grid(False)

    plt.show()


def plot_acf_pacf(x, n_lags):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 4))
    plot_acf(x, ax=axes[0], lags=n_lags)
    plot_pacf(x, ax=axes[1], lags=n_lags)

    plt.tight_layout()
    plt.show()


def plot_ccf(output, variables, n_lags=30, titles=None, ylim=(-0.9, 1)):

    def ccf_(x, y, nlags=30):
        ccf_left = ccf(y, x, nlags=nlags)[::-1][:-1]
        ccf_right = ccf(x, y, nlags=nlags)
        ccf_values = np.concatenate([ccf_left, ccf_right])
        lag_axis = np.arange(-(nlags - 1), nlags)
        return pd.Series(ccf_values, index=lag_axis)

    n_subplots = len(variables)
    if not titles:
        titles = ["output"] + ["" for _ in range(n_subplots)]

    fig, axes = plt.subplots(
        1, n_subplots, figsize=((n_subplots * 3) + 1, 3), sharey=True
    )

    for i, var_title in enumerate(zip(variables, titles[1:])):
        var, title = var_title

        ccf_i = ccf_(output, var, nlags=n_lags)

        idx_max_corr = np.argmax(np.abs(ccf_i))
        idx_in_series = ccf_i.index[idx_max_corr]
        value_in_series = ccf_i.values[idx_max_corr]
        segment_x = [ccf_i.index[idx_max_corr], ccf_i.index[idx_max_corr]]
        segment_y = [0, ccf_i.values[idx_max_corr]]

        axes[i].plot(ccf_i, zorder=1)
        axes[i].scatter(idx_in_series, value_in_series, zorder=2)
        axes[i].plot(segment_x, segment_y, c="darkgrey", zorder=0)

        axes[i].axvline(x=0, c="lightgrey", zorder=0)
        axes[i].axhline(y=0, c="lightgrey", zorder=0)
        axes[i].set_xlim(-n_lags, n_lags)
        axes[i].set_ylim(*ylim)
        axes[i].set_title(title)

    fig.suptitle(f"Crosscorrelation of {titles[0]} with:")

    plt.tight_layout()
    plt.show()


def plot_matched_results_with_plotly(data, modeldict, other_models=[]):

    time_index = data.index

    y = data[modeldict["colname"]]
    name = modeldict["name"]
    style = modeldict["style"]

    trace1 = go.Scatter(x=time_index, y=y, mode="lines", name=name, line=style)

    other_traces = []
    for modeldict in other_models:
        y = data[modeldict["colname"]]
        name = modeldict["name"]
        style = modeldict["style"]
        trace = go.Scatter(x=time_index, y=y, mode="lines", name=name, line=style)
        other_traces.append(trace)

    layout = go.Layout(
        title="Comparison", xaxis=dict(title="Index"), yaxis=dict(title="Values")
    )

    fig = go.Figure(data=[trace1] + other_traces, layout=layout)
    fig.show()
