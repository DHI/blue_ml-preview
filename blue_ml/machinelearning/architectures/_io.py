from blue_ml.io._io import _RestrictedUnpickler
from .base_class import BlueMLModel


def read(filename:str)->BlueMLModel:
    """Read a `BlueMLModel` from a file
    Parameters
    ----------
    filename : str
        File to read from

    Returns
    -------
    BlueMLModel
        Generic Blue_ML machine learning model

    Raises
    ------
    ValueError
        If the object loaded from the file is not a `BlueMLModel`
    """    

    with open(filename,'rb') as f:
        obj = _RestrictedUnpickler(f).load()
    if not isinstance(obj, (BlueMLModel)):
        raise ValueError(f"Object loaded from {filename} is not a valid Model.")
    return obj