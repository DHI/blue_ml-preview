import json
import sys
from sklearn.base import BaseEstimator
import numpy as np  
from blue_ml import __version__
from datetime import datetime
import zipfile
from typing import List, Dict, Any

from abc import ABC, abstractmethod
from keras.src.saving import serialization_lib
from tensorflow.keras.models import model_from_json
from blue_ml.machinelearning.architectures.keras.keras import BlueDense

'''
This module contains functions to serialize and deserialize objects to and from json format.
The files are then packed in zip file, including some meta data.


'''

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
        
def _EncodeDecode(ABC):
    @abstractmethod
    def encode(obj):...

    @abstractmethod
    def decode(dct):...


class SerializeObject(_EncodeDecode):
    def encode(obj):
        '''Serialize object to json dict'''
        dct_props = {}
        dct_props['__obj__.__name__'] = obj.__class__.__name__
        dct_props['__obj__.__module__'] = obj.__class__.__module__
        dct_props['__dict__'] = obj.__dict__.copy()

        return dct_props
    
    def decode(dct):
        module = dct['__obj__.__module__']
        name = dct['__obj__.__name__']
        if module in _safe_modules:
            cls = getattr(sys.modules[module], name)
            obj = cls.__new__(cls)
            
            if dct['__dict__'] is not None:
                obj.__dict__.update( **dct['__dict__'])
            return obj
        else:
            raise ValueError(f"Module {module} is not in safe modules")

class SerializeType(_EncodeDecode):
    def encode(obj):
        '''Serialize object type to json dict'''
        dct_props = {}
        dct_props['__type__.__name__'] = obj.__name__
        dct_props['__type__.__module__'] = obj.__module__

        return dct_props

    def decode(dct):
        module = dct['__type__.__module__']
        name = dct['__type__.__name__']
        if module in _safe_modules:
            cls = getattr(sys.modules[module], name)
            return cls
        else:
            raise ValueError(f"Module {module} is not in safe modules")

class JsonIO:
    
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()

            if BaseEstimator in obj.__class__.__mro__:
                return JsonIO.obj_to_json_dict(obj)
            
            if BlueDense in obj.__class__.__mro__:
                dct = JsonIO.obj_to_json_dict(obj)
                obj_model = dct['__dict__'].pop('model')
                dct['__dict__']['__keras__model__'] = serialization_lib.serialize_keras_object(obj_model)
                return dct

            if isinstance(obj, type):
                return JsonIO.type_to_json_dict(obj)
                
            return super(JsonIO.NpEncoder, self).default(obj)
        
    @staticmethod
    def obj_to_json_dict(obj:Any)->Dict:
        '''Serialize object to json dict'''

        dct_props = {}
        dct_props['__obj__.__name__'] = obj.__class__.__name__
        dct_props['__obj__.__module__'] = obj.__class__.__module__
        dct_props['__dict__'] = obj.__dict__.copy()

        return dct_props

    @staticmethod
    def type_to_json_dict(obj:type)->Dict:
        '''Serialize object type to json dict'''
        dct_props = {}
        dct_props['__type__.__name__'] = obj.__name__
        dct_props['__type__.__module__'] = obj.__module__

        return dct_props

    # Wrap and unwrap objects to store and read meta data associated with object
    @staticmethod
    def wrap_obj(obj:Any,**metakwargs) -> Dict:
        '''Wrap object in a dictionary with meta data'''
        dct_obj = {}
        # Automatically add version
        dct_obj['__version__'] = __version__
        # Add meta kwargs
        dct_obj.update(metakwargs)
        # The object is the main
        dct_obj['__object__'] = obj
        return dct_obj
    
    @staticmethod
    def unwrap_obj(dct:Dict)->Any:
        '''Unwrap object from dictionary'''
        return dct['__object__']

    @staticmethod    
    def deserialize_cls(dct):
        if '__type__.__name__' and '__type__.__module__' in dct:
            cls = getattr(sys.modules[dct['__type__.__module__']], dct['__type__.__name__'])

            return cls
        
        # Generic object
        if '__obj__.__name__' and '__obj__.__module__' in dct:
            module = dct['__obj__.__module__']
            name = dct['__obj__.__name__']
            if module in _safe_modules:
                cls = getattr(sys.modules[module], name)
                obj = cls.__new__(cls)
                
                if dct['__dict__'] is not None:
                    obj.__dict__.update( **dct['__dict__'])
                return obj
            else:
                raise ValueError(f"Module {module} is not in safe modules")
            
        if '__keras__model__' in dct:
             model = model_from_json(json.dumps(dct.pop('__keras__model__')))
             dct['model'] = model
             return dct
        
        return dct

    @staticmethod  
    def json_dumps(obj):
        return json.dumps(JsonIO.wrap_obj(obj), indent=4, cls=JsonIO.NpEncoder)

    @staticmethod  
    def json_load(json_str): 
        dct_wrapped = json.load(json_str, object_hook=JsonIO.deserialize_cls)
        return dct_wrapped

    @staticmethod  
    def to_json(obj, file_path, write_mode='w'):
        json_obj = JsonIO.json_dumps(obj)
        with open(file_path, write_mode) as f:
            f.write(json_obj)

    @staticmethod  
    def from_json(file_path, read_mode='r'):
        with open(file_path, read_mode) as f:
            obj = JsonIO.json_load(f)
        return JsonIO.unwrap_obj(obj)

class ZipIO:

    @staticmethod
    def verify_zip(zipfilestream):
        
        if 'meta.json' not in [f.filename for f in zipfilestream.filelist ]:
            raise ValueError('Not a bmf object')
            
    @staticmethod
    def write_zip(filepath, objects):

        meta = {
            "blue_ml.__version__": __version__,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_objects": len(objects),
            "objects": list(objects.keys())
        }

        # Create a new zip file or open an existing one
        with zipfile.ZipFile(filepath, 'w') as zipf:
            with zipf.open(f"meta.json", "w") as fwrite:
                # Meta data to JSON
                json_obj = json.dumps(meta, indent=4, cls=JsonIO.NpEncoder).encode("utf-8")
                # Write in zip file
                fwrite.write(json_obj)

            # Write a file directly into the zip file
            for key, value in objects.items():
                with zipf.open(f"{key}.json", "w") as fwrite:
                    # Add Meta data
                    wrapped_obj = JsonIO.wrap_obj(value, __name__=key)
                    # Serialize object to json
                    json_obj = json.dumps(wrapped_obj, indent=4, cls=JsonIO.NpEncoder).encode("utf-8")
                    # Save to zip file
                    fwrite.write(json_obj)

    @staticmethod
    def read_zip(filepath):
        with zipfile.ZipFile(filepath, 'r') as zipf:
            # Ensure that the zip file is a blue_ml file (.bmf) object
            ZipIO.verify_zip(zipf)
            
            objects = {}
            for f in zipf.filelist:
                if f.filename == 'meta.json':
                    meta = json.loads(zipf.read(f.filename))
                    objects['meta'] = meta
                elif '.json' in f.filename:
                    data = json.loads(zipf.read(f.filename), object_hook=JsonIO.deserialize_cls)
                    objects[data['__name__']] = data['__object__']

            return  objects