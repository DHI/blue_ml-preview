import json
import pickle
import sys
import zipfile
from abc import ABC, abstractmethod
from datetime import datetime
from importlib import import_module
from io import BytesIO
from typing import Any, Dict

import numpy as np
from keras.src.models.functional import Functional
from keras.src.saving import saving_lib, serialization_lib
from sklearn.base import BaseEstimator
from tensorflow.keras.models import model_from_json

# from blue_ml.machinelearning.architectures.keras.keras import BlueDense


def get_version():
    # Import here to avoid circular imports
    from blue_ml import __version__

    return __version__


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only allows safe classes from safe modules.

    Currently just a linear list of modules.

    For extra security submodule names could be listed.

    Can also consider modules by type: e.g. machinelearning, Timeseries, etc.
    """

    _safe_modules = {
        "blue_ml.timeseries.transforms._transforms",
        "mikeio.eum._eum",
        "numpy.core.multiarray",
        "numpy",
        "blue_ml.timeseries.pipeline._pipeline",
        "blue_ml.machinelearning.architectures.keras.keras",
        "blue_ml.machinelearning.architectures.regression.gradient_boosting",
        "blue_ml.machinelearning.architectures.regression.linear",
        "builtins",
        "keras.src.models.functional",
        "keras.src.models.sequential",
        "tensorflow.python.trackable.data_structures",
        "sklearn.preprocessing._data",
        "_io",
    }

    def find_class(self, module, name):
        # Only allow safe classes from builtins.
        if module in self._safe_modules:
            return getattr(import_module(module), name)
        # Forbid everything else.
        raise pickle.UnpicklingError("global '%s.%s' is forbidden" % (module, name))


"""
This module contains functions to serialize and deserialize objects to and from json format.
The files are then packed in zip file, including some meta data.


"""


class _EncodeDecode(ABC):
    _safe_modules = {
        "blue_ml.timeseries.transforms._transforms",
        "mikeio.eum._eum",
        "numpy.core.multiarray",
        "numpy",
        "blue_ml.timeseries.pipeline._pipeline",
        "blue_ml.machinelearning.architectures.keras.keras",
        "blue_ml.machinelearning.architectures.regression.gradient_boosting",
        "blue_ml.machinelearning.architectures.regression.linear",
        "builtins",
        "keras.src.models.functional",
        "keras.src.models.sequential",
        "tensorflow.python.trackable.data_structures",
        "sklearn.preprocessing._data",
        "_io",
    }

    @abstractmethod
    def encode(obj): ...

    @abstractmethod
    def decode(dct): ...


class SerializeObject(_EncodeDecode):
    def encode(obj):
        """Serialize object to json dict"""
        dct_props = {}
        dct_props["__obj__.__name__"] = obj.__class__.__name__
        dct_props["__obj__.__module__"] = obj.__class__.__module__
        dct_props["__dict__"] = obj.__dict__.copy()

        return dct_props

    def decode(dct):
        module = dct["__obj__.__module__"]
        name = dct["__obj__.__name__"]
        if module in _EncodeDecode._safe_modules:
            cls = getattr(sys.modules[module], name)
            obj = cls.__new__(cls)

            if dct["__dict__"] is not None:
                obj.__dict__.update(**dct["__dict__"])
            return obj
        else:
            raise ValueError(f"Module {module} is not in safe modules")


class SerializeType(_EncodeDecode):
    def encode(obj):
        """Serialize object type to json dict"""
        dct_props = {}
        dct_props["__type__.__name__"] = obj.__name__
        dct_props["__type__.__module__"] = obj.__module__

        return dct_props

    def decode(dct):
        module = dct["__type__.__module__"]
        name = dct["__type__.__name__"]
        if module in _EncodeDecode._safe_modules:
            cls = getattr(sys.modules[module], name)
            return cls
        else:
            raise ValueError(f"Module {module} is not in safe modules")


class SerializeKerasModel(_EncodeDecode):
    def encode(obj, model_stream):
        model_name = obj.name
        filepath = f"{model_name}.keras"
        model_stream["__keras__model__"] = {"model": obj, "filepath": filepath}
        obj = {"__keras__model__": f"FILEPATH:{filepath}"}
        return obj

    def decode(dct, zipf):
        filepath = dct.pop("__keras__model__").split("FILEPATH:")[1]
        with zipf.open(filepath, "r") as fopen:
            byte_io = BytesIO(fopen.read())

        model = saving_lib._load_model_from_fileobj(
            byte_io, custom_objects=None, compile=True, safe_mode=True
        )

        return model


class JsonIO:
    """
    Class to handle json files."""

    class BlueEncoder(json.JSONEncoder):
        model_stream = {}

        def __init__(self, *params, **kwargs) -> None:
            super().__init__(*params, **kwargs)
            self.model_stream = {}

        def default(self, obj):
            if isinstance(obj, range):
                return list(obj)
            # Handling for numpy types
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()

            # Handling for custom classes
            if BaseEstimator in obj.__class__.__mro__:
                return SerializeObject.encode(obj)

            if (
                "blue_ml.machinelearning.architectures.keras.keras"
                in obj.__class__.__module__
            ):
                return SerializeObject.encode(obj)

            if Functional in obj.__class__.__mro__:
                return SerializeKerasModel.encode(obj, self.model_stream)

            if isinstance(obj, type):
                return SerializeType.encode(obj)

            return super(JsonIO.BlueEncoder, self).default(obj)

        def encode(self, obj):
            return super().encode(self.wrap_obj(obj)), self.model_stream

        # Wrap and unwrap objects to store and read meta data associated with object
        def wrap_obj(self, obj: Any, **metakwargs) -> Dict:
            """Wrap object in a dictionary with meta data"""
            dct_obj = {}
            # Automatically add version
            dct_obj["__version__"] = get_version()
            # Add meta kwargs
            dct_obj.update(metakwargs)
            # The object is the main
            dct_obj["__object__"] = obj
            return dct_obj

    class BlueDecoder(json.JSONDecoder):
        def __init__(self, zipf=None, *args, **kwargs):
            self.model_stream = {}
            self.zipf = zipf
            super().__init__(object_hook=self.deserialize_json, *args, **kwargs)

        def deserialize_json(self, dct):
            if "__type__.__name__" and "__type__.__module__" in dct:
                cls = SerializeType.decode(dct)
                return cls

            # Generic object
            if "__obj__.__name__" and "__obj__.__module__" in dct:
                obj = SerializeObject.decode(dct)
                return obj

            if "__keras__model__" in dct:
                dct = SerializeKerasModel.decode(dct, self.zipf)
                return dct

            return dct

        def decode(self, s, zipf=NotImplemented):
            obj = super().decode(s)
            if "model" in obj:
                return self.model_stream[obj["model"]]
            return obj

    # Wrap and unwrap objects to store and read meta data associated with object
    @staticmethod
    def wrap_obj(obj: Any, **metakwargs) -> Dict:
        """Wrap object in a dictionary with meta data"""
        dct_obj = {}
        # Automatically add version
        dct_obj["__version__"] = get_version()
        # Add meta kwargs
        dct_obj.update(metakwargs)
        # The object is the main
        dct_obj["__object__"] = obj
        return dct_obj

    @staticmethod
    def unwrap_obj(dct: Dict) -> Any:
        """Unwrap object from dictionary"""
        return dct["__object__"]


class ZipIO:
    """Class to handle zip files.
    Can pack multiple objects in a zip file + some meta data."""

    @staticmethod
    def verify_zip(zipfilestream):
        if "meta.json" not in [f.filename for f in zipfilestream.filelist]:
            raise ValueError("Not a bmf object")

    @staticmethod
    def write_zip(filepath: str, objects: Dict[str, Any]) -> None:
        meta = {
            "blue_ml.__version__": get_version(),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_objects": len(objects),
            "objects": list(objects.keys()),
        }

        # Create a new zip file or open an existing one
        with zipfile.ZipFile(filepath, "w") as zipf:
            with zipf.open("meta.json", "w") as fwrite:
                # Meta data to JSON
                json_obj = json.dumps(meta, indent=4)
                # Write in zip file
                fwrite.write(json_obj.encode("utf-8"))

            # Write a file directly into the zip file
            for key, value in objects.items():
                json_obj, model_dct = json.dumps(
                    value, indent=4, cls=JsonIO.BlueEncoder
                )

                # Serialize object to json

                with zipf.open(f"{key}.json", "w") as fwrite:
                    # Save to zip file
                    fwrite.write(json_obj.encode("utf-8"))

                if "__keras__model__" in model_dct:
                    # Serialize object to json
                    model = model_dct["__keras__model__"]["model"]
                    filepath = model_dct["__keras__model__"]["filepath"]
                    byte_io = BytesIO()
                    saving_lib._save_model_to_fileobj(
                        model, byte_io, weights_format="h5"
                    )
                    with zipf.open(filepath, "w") as fwrite:
                        # Save to zip file
                        fwrite.write(byte_io.getvalue())

    @staticmethod
    def read_zip(filepath: str) -> Dict:
        with zipfile.ZipFile(filepath, "r") as zipf:
            # Ensure that the zip file is a blue_ml file (.bmf) object
            ZipIO.verify_zip(zipf)
            filelist = [f.filename for f in zipf.filelist]
            objects = {}

            meta = json.loads(zipf.read("meta.json"))
            objects["meta"] = meta

            for name in meta["objects"]:
                filename_json = f"{name}.json"
                if filename_json not in filelist:
                    raise ValueError(f"Object {name} not found in zip file")

                data = JsonIO.BlueDecoder(zipf=zipf).decode(
                    zipf.read(filename_json).decode("utf-8")
                )

                objects[name] = data["__object__"]

            return objects
