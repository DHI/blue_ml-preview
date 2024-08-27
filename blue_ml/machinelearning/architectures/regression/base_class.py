import numpy as np
import pandas as pd

from typing import Optional, Union
from abc import abstractmethod

from darts import TimeSeries

from blue_ml.machinelearning.utils import get_values
from blue_ml.machinelearning.architectures import BlueMLModel
from blue_ml.dataprocessing.clustering import ClusteringTransformer


class BlueRegressionModel(BlueMLModel):

    # TODO: think better way of introducing covariate transformer
    def __init__(
        self, covariates_transformer: Optional[ClusteringTransformer] = None, **kwargs
    ):
        self.clustering_transformer = covariates_transformer
        self._initialize_model(**kwargs)

    @abstractmethod
    def _initialize_model(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        target: Union[pd.Series, TimeSeries],
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):
        if self.clustering_transformer is not None:
            covariates = self.clustering_transformer.expand_data_with_clusters(
                covariates
            )
        target_values = get_values(target)

        super().fit(target=target_values.ravel(), covariates=covariates)

    def predict(
        self,
        covariates: Union[pd.DataFrame, TimeSeries],
    ) -> np.array:

        if self.clustering_transformer is not None:
            # TODO: we need to make sure that all clusters are present in covariates,
            # otherwise add columns of 0

            # The model has been fit with a clustered class
            covariates = self.clustering_transformer.expand_data_with_clusters(
                covariates
            )

        return super().predict(covariates=covariates)
