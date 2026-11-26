"""Label handling for joblib models shared by training and evaluation."""
import numpy as np


class ModeXGBClassifier:
    """Fit XGBoost with contiguous class IDs and predict mode names."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.estimator.fit(X, encoded)
        return self

    def predict(self, X):
        encoded = self.estimator.predict(X)
        return self.classes_[encoded.astype(np.intp)]

    @property
    def feature_importances_(self):
        return self.estimator.feature_importances_
