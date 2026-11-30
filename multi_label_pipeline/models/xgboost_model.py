import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class LabelwiseXGBoost(ClassifierMixin,BaseEstimator):
    """Explicit fit-only positive weights differ between the three binary models."""
    def __init__(self,parameters): self.parameters=parameters
    def fit(self,X,y):
        from xgboost import XGBClassifier
        self.estimators_=[XGBClassifier(**p).fit(X,y[:,j]) for j,p in enumerate(self.parameters)]
        self.classes_=[m.classes_ for m in self.estimators_]
        return self
    def predict_proba(self,X): return [m.predict_proba(X) for m in self.estimators_]


def build(cfg,seed,y):
    from xgboost import XGBClassifier
    from .settings import resolve,complete
    params=[resolve(cfg['model_params']['xgboost'],cfg,seed,y,j) for j in range(3)]
    for p in params: complete(XGBClassifier,p)
    return LabelwiseXGBoost(params)
