"""Shared fit/predict_proba API; each algorithm lives in its own file."""
from importlib import import_module
import numpy as np
from .. import MODEL_ORDER
from ..metrics import validate_probabilities
from ..splits import validate_y

MODULES = {'rf':'random_forest','lightgbm':'lightgbm_model','lr':'logistic_regression',
           'chain':'classifier_chain','catboost':'catboost_model','xgboost':'xgboost_model','svm':'svm'}


def check_dependencies(names):
    modules={'sklearn','numpy','joblib','matplotlib','openpyxl','iterstrat'}
    if set(names)&{'cnn','mlp'}:modules.add('torch')
    for name in ['lightgbm','catboost','xgboost']:
        if name in names:modules.add(name)
    failures=[]
    for name in sorted(modules):
        try:import_module(name)
        except (ImportError,OSError) as e:failures.append(f'{name}: {e}')
    if failures:raise ValueError('Install requirements_multi_label.txt before training:\n'+'\n'.join(failures))


class TabularModel:
    def __init__(self,name,cfg,seed): self.name,self.cfg,self.seed=name,cfg,seed
    def fit(self,X,y,sample_ids=None):
        validate_y(y)
        self.scaler_=None
        if self.name in ['lr','chain','svm']:
            from sklearn.preprocessing import StandardScaler
            self.scaler_=StandardScaler().fit(X);X=self.scaler_.transform(X)
        self.estimator_=import_module('.'+MODULES[self.name],__package__).build(self.cfg['training'],self.seed,y)
        self.estimator_.fit(X,y)
        self.details_={'model':self.name,'training_rows':len(y),'seed':self.seed,
                       'standardized':self.scaler_ is not None}
        return self
    def predict_proba(self,X):
        if self.scaler_ is not None:X=self.scaler_.transform(X)
        result=self.estimator_.predict_proba(X)
        if isinstance(result,list):
            result=np.column_stack([p[:,list(e.classes_).index(1)] for e,p in zip(self.estimator_.estimators_,result)])
        return validate_probabilities(result,len(X))


def make_model(name,config,seed=None):
    if name not in MODEL_ORDER:raise ValueError('Unknown model: '+name)
    seed=config['experiment']['seed'] if seed is None else seed
    if name in ['cnn','mlp']:
        from .neural import NeuralModel
        return NeuralModel(name,config,seed)
    return TabularModel(name,config,seed)
