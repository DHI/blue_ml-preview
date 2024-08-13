from sklearn.linear_model import LinearRegression

from blue_ml.machinelearning.architectures.base_class import BlueMLModel


class BlueLinearModel(BlueMLModel):
    def __init__(self):
        self.model = LinearRegression()

    def fit(self):
        return super().fit()

    def predict(self):
        return super().predict()
