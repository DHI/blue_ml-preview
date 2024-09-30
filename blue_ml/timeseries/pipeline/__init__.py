from ._pipeline import BluePipeline
from sklearn import set_config
from sklearn.utils._set_output import _wrap_method_output
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    MaxAbsScaler,
    RobustScaler,
    Normalizer,
    QuantileTransformer,
    PowerTransformer,
)

__all__ = [
    "BluePipeline",
]

# Hook to set the default output sklearn transforms
set_config(transform_output="blueml")

# Enable custom output wrapping for inverse_transform for all scalers
for __class__ in [
    StandardScaler,
    MinMaxScaler,
    MaxAbsScaler,
    RobustScaler,
    QuantileTransformer,
    PowerTransformer,
]:
    wrapped_method = _wrap_method_output(getattr(__class__, "inverse_transform"), "transform")
    setattr(__class__, "inverse_transform", wrapped_method)
