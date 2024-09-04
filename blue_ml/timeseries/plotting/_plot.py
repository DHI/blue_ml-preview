import matplotlib.pyplot as plt
import numpy as np


class _Plotter:
    def __init__(self, ts):
        self.ts = ts

    def __call__(self, group_by_attr=None, figsize=None):
        self.plot(group_by_attr=group_by_attr, figsize=figsize)

    # Plotting
    def plot(self, group_by_attr=None, figsize=None):

        ts = self.ts

        if group_by_attr is None:
            if figsize is None:
                figsize = (8, 4)
            fig, ax = plt.subplots()

            n_features = ts.n_features
            n_targets = ts.n_targets
            n_items = n_features + n_targets
            names = ts.features.names + ts.targets.names

            for k, v in ts._data_vars_features.items():
                x = v.time
                y = v.values[:, 0]
                ax.plot(x, y, target=k)

            for k, v in ts._data_vars_targets.items():
                x = v.time
                y = v.values[:, 0]
                ax.plot(x, y, target=k)

            ax.legend()

        else:
            unique_groups = ts.attrs_unique(group_by_attr)
            valid_groups_features = [
                ts.sel_attr({group_by_attr: ug}).n_features != 0 for ug in unique_groups
            ]
            valid_group_targets = [
                ts.sel_attr({group_by_attr: ug}).n_targets != 0 for ug in unique_groups
            ]
            n_features = np.sum(valid_groups_features)
            n_targets = np.sum(valid_group_targets)
            n_items = n_features + n_targets
            names = [i for i, j in zip(unique_groups, valid_groups_features) if j] + [
                i for i, j in zip(unique_groups, valid_group_targets) if j
            ]

            # Init plot
            if figsize is None:
                figsize = (8, 3 * n_items)
            fig, axs = plt.subplots(nrows=n_items, figsize=figsize, sharex=True)

            c = 0
            for i, (g, cond) in enumerate(zip(unique_groups, valid_groups_features)):
                if cond:
                    ts_subset = ts.features.sel_attr({group_by_attr: g})
                    for k, v in ts_subset._data_vars_features.items():
                        x = v.time
                        y = v.values[:, 0]
                        axs[c].plot(x, y, target=k)
                    axs[c].legend()
                    axs[c].set_title("Features: " + str(g))
                    c += 1

            for i, (g, cond) in enumerate(zip(unique_groups, valid_group_targets)):
                if cond:
                    ts_subset = ts.targets.sel_attr({group_by_attr: g})
                    for k, v in ts_subset._data_vars_targets.items():
                        x = v.time
                        y = v.values[:, 0]
                        axs[c].plot(x, y, target=k)
                    axs[c].legend()
                    axs[c].set_title("targets: " + str(g))
                    c += 1

    def time(self, ax=None, group_by_attr=None):
        ts = self.ts
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))

        plt_sts = dict(solid_capstyle="butt", lw=1)
        plt_sts_features = dict(c="r")
        plt_sts_targets = dict(c="b")

        if group_by_attr is None:
            n_features = ts.n_features
            n_targets = ts.n_targets
            n_items = n_features + n_targets
            names = ts.features.names + ts.targets.names

            for i, (k, v) in enumerate(ts.features.items()):
                time = v.time
                values = ~np.isnan(v.values)[:, 0] * i
                ax.plot(time, values, **plt_sts_features, **plt_sts)

            for i, (k, v) in enumerate(ts.targets.items()):
                time = v.time
                values = ~np.isnan(v.values)[:, 0] * (i + n_features)
                ax.plot(time, values, **plt_sts_targets, **plt_sts)

        else:
            unique_groups = ts.attrs_unique(group_by_attr)
            valid_groups_features = [
                ts.sel_attr({group_by_attr: ug}).n_features != 0 for ug in unique_groups
            ]
            valid_group_targets = [
                ts.sel_attr({group_by_attr: ug}).n_targets != 0 for ug in unique_groups
            ]
            n_features = np.sum(valid_groups_features)
            n_targets = np.sum(valid_group_targets)
            n_items = n_features + n_targets
            names = [i for i, j in zip(unique_groups, valid_groups_features) if j] + [
                i for i, j in zip(unique_groups, valid_group_targets) if j
            ]

            c = 0
            for i, (g, cond) in enumerate(zip(unique_groups, valid_groups_features)):
                if cond:
                    ts_subset = ts.features.sel_attr({group_by_attr: g})
                    time = ts_subset.time
                    values = ~np.isnan(ts_subset.values)[:, 0] * c
                    ax.plot(time, values, **plt_sts_features, **plt_sts)
                    c += 1

            for i, (g, cond) in enumerate(zip(unique_groups, valid_group_targets)):
                if cond:
                    ts_subset = ts.targets.sel_attr({group_by_attr: g})
                    time = ts_subset.time
                    values = ~np.isnan(ts_subset.values)[:, 0] * c
                    ax.plot(time, values, **plt_sts_targets, **plt_sts)
                    c += 1

        # Dummy plots for legend
        ax.plot(
            [np.nan],
            [np.nan],
            target="Feature (n={})".format(n_features),
            **plt_sts_features,
        )
        ax.plot(
            [np.nan],
            [np.nan],
            target="target (n={})".format(n_targets),
            **plt_sts_targets,
        )

        # Plot time available
        time_in = ts.time
        if not ts.is_time_valid:
            time_out = ts._time_all
            ax.plot(
                time_out,
                [-1] * len(time_out),
                c="k",
                ls="--",
                solid_capstyle="butt",
                target="Time, all",
            )
            ax.fill_betweenx(
                [-1.5, n_items + 0.5],
                time_out[0],
                time_out[-1],
                facecolor="k",
                alpha=0.1,
                zorder=-1,
            )

        ax.fill_betweenx(
            [-1.5, n_items + 0.5],
            time_in[0],
            time_in[-1],
            facecolor="k",
            alpha=0.2,
            zorder=-1,
        )
        ax.plot(
            time_in,
            [-1] * len(time_in),
            c="k",
            lw=2,
            solid_capstyle="butt",
            target="Time, joint",
        )

        # Format plot
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.set_ylim(-1.5, n_items - 0.5)

        ax.invert_yaxis()
        ax.set_yticks(np.arange(-1, len(names)))
        ax.set_yticktargets(["Time available"] + names)

        ax.grid(axis="x")
        ax.grid(axis="y", ls=":")
