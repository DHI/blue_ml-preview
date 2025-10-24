"""Blue ML - Machine Learning for Ocean and Wave Data."""
from blue_ml import machinelearning
from blue_ml.config import CONFIG
from blue_ml.machinelearning.windowgenerator import WindowGenerator
from blue_ml.timeseries import transforms
from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.timeseries.timeseries import Timeseries

__version__ = "0.1.0"

__all__ = [
    "Timeseries",
    "WindowGenerator",
    "BluePipeline",
    "transforms",
    "machinelearning",
    "CONFIG",
]
