"""Shared fit/predict_proba API; each algorithm lives in its own file."""
import warnings
from importlib import import_module
import numpy as np
from .. import MODEL_ORDER
from ..metrics import validate_probabilities
from ..splits import validate_y
from .settings import effective,safe

MODULES = {'rf':'random_forest','lightgbm':'lightgbm_model','lr':'logistic_regression',
           'chain':'classifier_chain','catboost':'catboost_model','xgboost':'xgboost_model','svm':'svm'}


def check_dependencies(names):
    modules={'sklearn','numpy','joblib','matplotlib','openpyxl','iterstrat'}
    if set(names)&{'cnn','mlp'}: modules.add('torch')
    for name in ['lightgbm','catboost','xgboost']:
        if name in names: modules.add(name)
    failures=[]
    for name in sorted(modules):
        try: import_module(name)
        except (ImportError,OSError) as e: failures.append(f'{name}: {e}')
    if failures: raise ValueError('Install requirements_multi_label.txt before training:\n'+'\n'.join(failures))


def check_model_parameters(cfg):
    """Check every adapter before the first fit, rather than failing mid-run."""
    from .settings import complete
    from sklearn.linear_model import LogisticRegression
    complete(LogisticRegression,{**cfg['meta_lr'],'random_state':cfg['experiment']['seed']})
    y=np.array([[0,1,0],[1,0,1]])
    for name in cfg['experiment']['models']:
        if name in MODULES:
            import_module('.'+MODULES[name],__package__).build(cfg,cfg['experiment']['seed'],y)
        else:
            import inspect
            import torch
            p=cfg['model_params'][name]
            if set(p['optimizer'])!=set(inspect.signature(torch.optim.AdamW).parameters)-{'params'}:
                raise ValueError('AdamW settings must explicitly match the installed API.')
            if p['validation_log_loss']!='unweighted': raise ValueError('Epoch selection uses unweighted validation log loss.')
            import_module('.'+name,__package__).build_network(p['architecture'])


class TabularModel:
    def __init__(self,name,cfg,seed): self.name,self.cfg,self.seed=name,cfg,seed
    def fit(self,X,y,sample_ids=None):
        validate_y(y);self.scaler_=None
        if self.name in ['lr','chain','svm']:
            from sklearn.preprocessing import StandardScaler
            self.scaler_=StandardScaler(**self.cfg['training']['standard_scaler']).fit(X)
            X=self.scaler_.transform(X)
        self.estimator_=import_module('.'+MODULES[self.name],__package__).build(self.cfg,self.seed,y)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');self.estimator_.fit(X,y)
        self.details_={'model':self.name,'training_rows':len(y),'seed':self.seed,'device':'cpu',
            'configured_parameters':self.cfg['model_params'][self.name],
            'standard_scaler':None if self.scaler_ is None else self.scaler_.get_params(),
            'wrapper_n_jobs':1,'effective_estimators':effective(self.estimator_),
            'warnings':[str(w.message) for w in caught],
            'convergence_warnings':[str(w.message) for w in caught if w.category.__name__=='ConvergenceWarning']}
        return self
    def predict_proba(self,X):
        if self.scaler_ is not None: X=self.scaler_.transform(X)
        result=self.estimator_.predict_proba(X)
        if isinstance(result,list):
            result=np.column_stack([p[:,list(e.classes_).index(1)] for e,p in zip(self.estimator_.estimators_,result)])
        return validate_probabilities(result,len(X))


def make_model(name,config,seed=None):
    if name not in MODEL_ORDER: raise ValueError('Unknown model: '+name)
    seed=config['experiment']['seed'] if seed is None else seed
    if name in ['cnn','mlp']:
        from .neural import NeuralModel
        return NeuralModel(name,config,seed)
    return TabularModel(name,config,seed)
