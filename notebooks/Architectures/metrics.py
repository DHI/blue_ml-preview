from typing import Any
from pandas.io.formats.style import Styler


def format_skill(cc: Any) -> Styler:
    """
    Format and style skill metrics from a calibration/verification object.

    The input object ``cc`` is expected to support the method chain
    ``cc.skill().to_dataframe()``, which must return a :class:`pandas.DataFrame`
    containing at least the following numeric columns:

    - ``"n"``
    - ``"bias"``
    - ``"rmse"``
    - ``"urmse"``
    - ``"mae"``
    - ``"cc"``
    - ``"si"``
    - ``"r2"``

    The returned :class:`pandas.io.formats.style.Styler` applies numeric
    formatting, color gradients, and highlighting so the table can be rendered
    directly in notebooks.
    """
    df_skill = cc.skill().to_dataframe()

    abs_bias = df_skill["bias"].abs().max()

    df_skill_styled = (
        df_skill.style.format(
            {
                "n": "{:.0f}",
                "bias": "{:+.3f}",
                "rmse": "{:.3f}",
                "urmse": "{:.3f}",
                "mae": "{:.3f}",
                "cc": "{:.3f}",
                "si": "{:.3f}",
                "r2": "{:.3f}",
            }
        )
        .background_gradient(cmap="Greens", subset=["n"])
        .background_gradient(
            cmap="coolwarm", subset=["bias"], vmin=-abs_bias, vmax=abs_bias
        )
        .background_gradient(cmap="GnBu_r", subset=["rmse"])
        .background_gradient(cmap="GnBu_r", subset=["urmse"])
        .background_gradient(cmap="GnBu_r", subset=["mae"])
        .background_gradient(cmap="GnBu", subset=["cc"])
        .background_gradient(cmap="GnBu_r", subset=["si"])
        .background_gradient(cmap="GnBu", subset=["r2"])
        .highlight_max(subset=["cc", "r2"], props="font-weight: bold;")
        .highlight_min(
            subset=["rmse", "urmse", "mae", "si"], props="font-weight: bold;"
        )
    )

    return df_skill_styled
