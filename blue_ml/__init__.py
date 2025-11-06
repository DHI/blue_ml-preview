"""Blue ML - Machine Learning for Ocean and Wave Data."""
import os

# Suppress TensorFlow INFO messages (keep WARNING and ERROR)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')

from importlib.metadata import version as get_version

from blue_ml import machinelearning
from blue_ml.config import CONFIG
from blue_ml.machinelearning.windowgenerator import WindowGenerator
from blue_ml.timeseries import transforms
from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.timeseries.timeseries import Timeseries

__version__ = get_version(__package__)

__all__ = [
    "Timeseries",
    "WindowGenerator",
    "BluePipeline",
    "transforms",
    "machinelearning",
    "CONFIG",
]
