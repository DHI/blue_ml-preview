import pickle
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from blue_ml.timeseries import Timeseries


class BlueMLModel(ABC):

    @abstractmethod
    def __init__(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        series: Timeseries,
    ):

        X_ = series.features.values
        y_ = series.targets.values
        if y_.shape[1] == 1:
            y_ = y_.ravel()

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        series: Timeseries,
    ) -> np.array:

        X_ = series.features.values
        return self.model.predict(X_)

    def pickle(self, model_name: str, model_folder: Optional[str] = "./"):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "wb") as f:
            pickle.dump(self.__dict__, f)

    def unpickle(self, model_name: str, model_folder: str):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "rb") as f:
            model_as_dict = pickle.load(f)

        for method, value in model_as_dict.items():
            setattr(self, method, value)

    # Sort of duplicate for the above, but this isn't on the dictionary
    def write(self, filename:str):
        """Export the model to a file

        Uses the `pickle` module to write the model to a file.

        Parameters
        ----------
        filename : str
            File to write to

        Returns
        -------
        None
        """        
        with open(filename, "wb") as f:
            pickle.dump(self, f)
