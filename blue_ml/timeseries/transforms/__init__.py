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
    IncludeCorrelatedLaggedFeatures,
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
    "IncludeCorrelatedLaggedFeatures",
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


'''
TL:DR - sklearn transforms is integrated in Timeseries module, accepting and returning BlueML Timeseries objects.

For ease of use we include the popular sklearn scalers in the transforms module.
This allows for easy access to the scalers when building a pipeline.

To futher improve the integration of the scalers with the pipeline,
we need to apply 2x modifications to the scalers:
    1. We define the output of the transform method to be a BlueML Timeseries object.
    2. We set the output of the inverse_transform method to be the same as the transform method (a BlueML Timeseries object).
'''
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




