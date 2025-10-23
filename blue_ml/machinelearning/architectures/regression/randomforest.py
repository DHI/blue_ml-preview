from typing import Optional

from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]
from sklearn.feature_selection import RFECV  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueForest(BlueRegressionModel):
    def _initialize_model(self, params: Optional[dict] = None):
        # Extract parameters with defaults
        all_params = params or {}
        rf_params = all_params.get('rf_params', {})
        use_rfecv = all_params.get('use_rfecv', False)
        rfecv_params = all_params.get('rfecv_params', {})
        
        self._use_rfecv = use_rfecv
        estimator = RandomForestRegressor(**rf_params)
        if self._use_rfecv:
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator
