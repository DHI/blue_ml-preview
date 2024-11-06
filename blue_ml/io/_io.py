
import pickle
from importlib import import_module

class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only allows safe classes from safe modules.
    
    Currently just a linear list of modules.

    For extra security submodule names could be listed.
    
    Can also consider modules by type: e.g. machinelearning, Timeseries, etc.
    """

    _safe_modules = {
        'blue_ml.timeseries.transforms._transforms',
        'mikeio.eum._eum',
        'numpy.core.multiarray',
        'numpy',
        'blue_ml.timeseries.pipeline._pipeline',
        'blue_ml.machinelearning.architectures.keras.keras',
        'blue_ml.machinelearning.architectures.regression.gradient_boosting',
        'blue_ml.machinelearning.architectures.regression.linear',
        'builtins',
        'keras.src.models.functional',
        'keras.src.models.sequential',
        'tensorflow.python.trackable.data_structures',
        'sklearn.preprocessing._data',
        '_io',

    }

    def find_class(self, module, name):
        # Only allow safe classes from builtins.
        if module in self._safe_modules:
            return getattr(import_module(module), name)
        # Forbid everything else.
        raise pickle.UnpicklingError("global '%s.%s' is forbidden" %  (module, name))

