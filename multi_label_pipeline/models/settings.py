"""Resolve only prespecified fit-local values; reject incomplete public API settings."""
import inspect
import json
import numpy as np


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [safe(v) for v in value]
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return str(value)
    if value is None or isinstance(value, (str,bool,int,float)): return value
    return repr(value)


def resolve(value, cfg, seed, y=None, label=None):
    if isinstance(value, dict): return {k: resolve(v,cfg,seed,y,label) for k,v in value.items()}
    if isinstance(value, list): return [resolve(v,cfg,seed,y,label) for v in value]
    if value == 'fit_seed': return seed
    if value == 'training_jobs': return cfg['training']['jobs']
    if value == 'fit_negative_positive_ratio':
        weights=(len(y)-y.sum(0))/y.sum(0)
        return float(weights[label]) if label is not None else weights.tolist()
    if value == 'NaN': return float('nan')
    return value


def complete(cls, params, extra=()):
    if cls.__module__.startswith('catboost'):
        keys=set(inspect.signature(cls.__init__).parameters)-{'self'}
    else:
        keys=set(cls().get_params(deep=False))
    missing=keys-set(params)
    unknown=set(params)-keys-set(extra)
    if missing or unknown:
        raise ValueError(f'{cls.__name__} parameters do not match this library version: missing={sorted(missing)}, unknown={sorted(unknown)}. Pin the tested versions or explicitly update the protocol.')
    return params


def binary_models(cls, cfg, name, seed, y, extra=()):
    from sklearn.multioutput import MultiOutputClassifier
    # MultiOutputClassifier clones the same settings. XGB weights need separate values.
    p=resolve(cfg['model_params'][name],cfg,seed,y,0)
    complete(cls,p,extra)
    return MultiOutputClassifier(cls(**p),n_jobs=1)


def effective(estimator):
    if hasattr(estimator,'estimators_'):
        return [effective(m) for m in estimator.estimators_]
    record={'estimator':type(estimator).__name__,'parameters':safe(estimator.get_params(deep=False))}
    if hasattr(estimator,'get_all_params'): record['engine_parameters']=safe(estimator.get_all_params())
    if hasattr(estimator,'get_booster'): record['engine_parameters']=json.loads(estimator.get_booster().save_config())
    if hasattr(estimator,'booster_'): record['engine_parameters']=safe(estimator.booster_.params)
    if hasattr(estimator,'n_iter_'): record['n_iter']=safe(estimator.n_iter_)
    if hasattr(estimator,'fit_status_'): record['fit_status']=int(estimator.fit_status_)
    if hasattr(estimator,'_gamma'): record['resolved_gamma']=float(estimator._gamma)
    return record
