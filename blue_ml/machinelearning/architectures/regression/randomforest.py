from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]
from sklearn.feature_selection import RFECV  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueForest(BlueRegressionModel):
    def _initialize_model(
        self, rf_params: dict = {}, *, use_rfecv: bool = False, rfecv_params: dict = {}
    ):
        self._use_rfecv = use_rfecv
        estimator = RandomForestRegressor(**rf_params)
        if self._use_rfecv:
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator
