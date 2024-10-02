import numpy as np

from typing import Optional
from abc import abstractmethod

from blue_ml.timeseries import Timeseries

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
        series: Timeseries,
    ):
        if self.clustering_transformer is not None:
            # TODO: adapt clustering transformer for Timeseries
            # covariates = self.clustering_transformer.expand_data_with_clusters(
            #     covariates
            # )
            pass

        super().fit(series=series)

    def predict(
        self,
        series: Timeseries,
    ) -> np.array:

        if self.clustering_transformer is not None:
            # TODO: we need to make sure that all clusters are present in covariates,
            # otherwise add columns of 0
            # TODO: adapt clustering transformer for Timeseries
            # covariates = self.clustering_transformer.expand_data_with_clusters(
            #     covariates
            # )
            # The model has been fit with a clustered class
            # covariates = self.clustering_transformer.expand_data_with_clusters(
            #     covariates
            # )
            pass

        return super().predict(series=series)
