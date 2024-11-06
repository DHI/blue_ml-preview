from sklearn import set_config
from sklearn.utils._set_output import _wrap_method_output
from ._base_class import read

from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from ._transforms import (
    AppliedFunction,
    IncludeTemporalDifference,
    DecomposeDirections,
    ReplaceZerosWithValue,
    IncludeLaggedFeatures,
    AssertNames,
    Resample,
    Rename,
    Scale,
    FFTHarmonics,
    FillMissing,
    TimeAsFeature,
    DropNaN,
    DropVars,
)

__all__ = [
    "read",
    "AppliedFunction",
    "DecomposeDirections",
    "ReplaceZerosWithValue",
    "IncludeTemporalDifference",
    "IncludeLaggedFeatures",
    "AssertNames",
    "Resample",
    "Rename",
    "Scale",
    "FFTHarmonics",
    "FillMissing",
    "TimeAsFeature",
    "DropNaN",
    "DropVars",
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "PowerTransformer",
    "QuantileTransformer",
    "RobustScaler",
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




