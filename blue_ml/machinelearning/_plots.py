import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import modelskill as ms


def timeseries(
    df_test,
    df_predict,
    ts_window="28days",
    x_date_format="%Y-%m-%d",
    no_plots=3,
    dist="even",
    axlim=None,
):
    y_min, y_max = None, None
    if axlim is not None:
        y_min, y_max = axlim

    # Select subsets in time
    ## Minimum and maximum timestep indices
    idx_tmin = 0
    idx_tmax = len(df_test[: df_test.index[-1] - pd.Timedelta(ts_window)])

    if dist == "even":
        di = idx_tmax // (no_plots - 1)
        idx = [idx_tmin + i * di for i in range(no_plots)]
        tdx0 = pd.to_datetime([df_test.index[i] for i in idx])
        tdx1 = tdx0 + pd.Timedelta(ts_window)

    if dist == "random":
        idx = np.random.randint(idx_tmin, idx_tmax, no_plots)
        tdx0 = pd.to_datetime([df_test.index[i] for i in idx])
        tdx1 = tdx0 + pd.Timedelta(ts_window)

    fig, axs = plt.subplots(no_plots, 1, figsize=(10, 3 * no_plots), sharex=False)

    for i, ax in enumerate(axs):
        ax.plot(df_test.loc[tdx0[i] : tdx1[i]], label="Truth")
        ax.plot(df_predict.loc[tdx0[i] : tdx1[i]], label="Prediction")

        # Formatting
        ax.xaxis.set_major_formatter(mdates.DateFormatter(x_date_format))
        ax.set_xlim(mdates.date2num([tdx0[i], tdx1[i]]))
        ax.set_ylabel(df_predict.columns[0])
        ax.set_ylim(y_min, y_max)
        ax.grid(ls="--")

        # Legend
        if i == 0:
            ax.legend()

    return fig, axs


def scatter(df_test, df_predict, axlim=None):
    y_min, y_max = None, None
    if axlim is not None:
        y_min, y_max = axlim

    # Model skill implementation
    ms.settings.load_style(name="MOOD")
    cpr = ms.match(df_test, df_predict)
    s = cpr.plot.scatter(fit_to_quantiles=True, show_points=True, skill_table=True)
    # Custom formatting
    ax = plt.gca()
    ax.set_xlabel("Truth")
    ax.set_ylabel("Prediction")
    ax.set_title(df_predict.columns[0])
    ax.set_xlim(y_min, y_max)
    ax.set_ylim(y_min, y_max)
    return s
