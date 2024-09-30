from ._pipeline import BluePipeline
from sklearn import set_config

__all__ = [
    "BluePipeline",
]

set_config(transform_output="blueml")
