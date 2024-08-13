import pickle
from abc import ABC, abstractmethod

from typing import Optional


class BlueMLModel(ABC):

    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def predict(self):
        pass

    def pickle(self, model_name: str, model_folder: Optional[str] = "./"):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "wb") as f:
            pickle.dump(self.__dict__, f)

    def unpickle(self, model_name: str, model_folder: str = "./"):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "rb") as f:
            model_as_dict = pickle.load(f)

        for method, value in model_as_dict.items():
            setattr(self, method, value)
