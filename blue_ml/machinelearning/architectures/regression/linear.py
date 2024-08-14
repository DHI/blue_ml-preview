from sklearn.linear_model import LinearRegression

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueLinearModel(BlueRegressionModel):

    def _initialize_model(self, params: dict | None = None):
        self.model = LinearRegression(**params)
