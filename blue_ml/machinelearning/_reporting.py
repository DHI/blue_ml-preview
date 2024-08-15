from typing import Any
from IPython.display import display, Markdown, Latex
import pandas as pd
from ..timeseries._timeseries import Timeseries
from ._plots import timeseries, scatter
import matplotlib.pyplot as plt
import modelskill as ms


def printm(str):
    """Short-hand markdown printer

    Parameters
    ----------
    str : string
        Text to print in markdown format
    """
    display(Markdown(str))


class AutoReport:

    def __init__(self, model):
        self.model = model

    def __call__(self, ts_test, axlim=None):
        self.report(ts_test, axlim=axlim)

    def evaluate(self, ts_test):
        # Create a DataFrame
        df_metrics = pd.DataFrame(self.model.evaluate(ts_test))
        # Convert DataFrame to markdown table string
        markdown_table = df_metrics.to_markdown(index=True)
        # Print the markdown table string
        printm(markdown_table)

    def skilltable(self, df_test, df_predict):
        # Model skill implementation
        cpr = ms.match(df_test, df_predict)
        # Create n  DataFrame
        df_metrics = cpr.skill().to_dataframe()
        # Convert DataFrame to markdown table string
        markdown_table = df_metrics.to_markdown(index=True)
        # Print the markdown table string
        printm(markdown_table)

    def _model_summary(self):

        x = []

        def getstr(str):
            x.append(str)

        self.model.model.summary(print_fn=getstr)

        y = []
        y.append("```")
        for xi in x:
            yi = "" + xi + "\n"
            y.append(yi)
        y.append("```")

        return "".join(y)

    def summary(self):
        def print_sts(sts, heading=""):
            if not hasattr(sts, "__len__"):
                sts = [sts]
            sts_str = "\n  ".join(["- ```" + str(l) + "```" for l in sts])
            return f"### model.{heading} : \n  {sts_str} "

        str_title = f"# Model : `**{self.model.name}**'"
        str_head1 = "## Model settings"
        str_head11 = "### Summary"
        str_sum = self._model_summary()

        str_lss = print_sts(self.model.loss, "loss")
        str_met = print_sts(self.model.metrics, "metrics")
        str_opt = print_sts(self.model.optimizer, "optimizer")
        str_cbk = print_sts(self.model.callbacks, "callbacks")

        str_head2 = "## Time series windowing"
        str_wind0 = f"- Total window size : {self.model.window.total_window_size}"
        str_wind1 = f"- Input indices: {self.model.window.input_indices}"
        str_wind2 = f"- Label indices: {self.model.window.label_indices}"

        str_mod = "\n".join(
            [
                str_title,
                str_head1,
                str_head11,
                str_sum,
                str_lss,
                str_met,
                str_opt,
                str_cbk,
                str_head2,
                str_wind0,
                str_wind1,
                str_wind2,
            ]
        )
        printm(str_mod)

    def report(self, ts_test, axlim=None):
        # For now only Timeseries is compatible
        if not isinstance(ts_test, Timeseries):
            raise ValueError("ts_test must be a Timeseries")

        df_predict = self.model.predict(ts_test, verbose=False)

        df_test = ts_test.labels.to_dataframe()

        # Title

        # Model Summary
        self.summary()

        # Training
        ## Header
        printm("---\n# Training")
        ## Plot
        self.model.plot_history()
        plt.show()
        ## Metrics Table
        ### Create an empty DataFrame
        self.evaluate(ts_test)

        # Prediction
        ## Header
        printm("---\n# Validation")
        ## Plot Ts
        printm("### Time series plot")
        timeseries(df_test, df_predict, axlim=axlim)
        plt.show()
        ## Plot Scatter
        printm("### Scatter plot")
        scatter(df_test, df_predict, axlim=axlim)
        plt.show()
        ## Metrics Table
        printm("### Metrics")
        self.skilltable(df_test, df_predict)
