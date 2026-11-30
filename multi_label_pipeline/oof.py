"""Fit-only APIs, immutable fit checkpoints and one OOF write per sample/model."""
import numpy as np
from . import LABELS
from .config import fit_seed
from .models import make_model
from .model_io import save_model,load_model,state_fingerprint
from .models.settings import safe
from .metrics import validate_probabilities,evaluate,metric_rows
from .storage import json_hash,write_json,read_json,write_csv,save_npz,load_npz,artifact_hashes,sha256


def verify_artifacts(folder,hashes):
    for name,value in hashes.items():
        if not (folder/name).is_file() or sha256(folder/name)!=value: raise ValueError('Artifact changed: '+str(folder/name))


def _identity(folder,signature,name,seed):
    folder.mkdir(parents=True,exist_ok=True);path=folder/'identity.json'
    if path.exists() and read_json(path)['signature']!=signature: raise ValueError('Fit cache identity mismatch.')
    if not path.exists(): write_json(path,{'signature':signature,'model':name,'seed':seed})


def _fit(data,fit,name,cfg,seed,folder,factory):
    model=factory(name,cfg,seed)
    model.fit(data.X[fit],data.y[fit],sample_ids=data.ids[fit].copy())
    write_csv(folder/'training_ids.csv',[{'sample_id':str(s)} for s in data.ids[fit]])
    write_json(folder/'training.json',safe(model.details_))
    if hasattr(model,'history_'): write_csv(folder/'history.csv',model.history_)
    if hasattr(model,'internal_split_'):
        a,b=model.internal_split_;training_set=set(a)
        if set(a)&set(b) or set(a)|set(b)!=set(range(len(fit))): raise ValueError('Invalid early stopping split.')
        write_csv(folder/'internal_split.csv',[{'sample_id':str(data.ids[fit[i]]),
            'split':'fit' if i in training_set else 'early_stopping'} for i in range(len(fit))])
    return model


def fit_predict(data,fit,valid,name,cfg,seed,folder,factory=make_model):
    """Inner OOF only. The estimator API never receives validation y."""
    fit_ids,valid_ids=data.ids[fit],data.ids[valid]
    if set(fit_ids)&set(valid_ids): raise ValueError('Fit/evaluation ID leakage.')
    identity=json_hash({'dataset':data.fingerprint,'fit_ids':fit_ids.tolist(),'eval_ids':valid_ids.tolist(),
                        'model':name,'config':cfg,'seed':seed})
    _identity(folder,identity,name,seed);status=folder/'fit_status.json'
    if status.exists() and read_json(status).get('status')=='complete':
        verify_artifacts(folder,read_json(status)['artifacts']);saved=load_npz(folder/'predictions.npz')
        if not np.array_equal(saved['sample_ids'],valid_ids): raise ValueError('Cached prediction ID order mismatch.')
        return validate_probabilities(saved['probabilities'],len(valid))
    write_json(status,{'status':'running','signature':identity})
    try:
        print(f'    {name}: inner fit={len(fit)} predict={len(valid)} seed={seed}',flush=True)
        model=_fit(data,fit,name,cfg,seed,folder,factory)
        if cfg['artifacts']['save_inner_models']: model=save_model(model,folder,data.X[fit],cfg)
        before=state_fingerprint(model)
        p=validate_probabilities(model.predict_proba(data.X[valid]),len(valid))
        if state_fingerprint(model)!=before: raise ValueError('Inner prediction changed learned parameters.')
        save_npz(folder/'predictions.npz',sample_ids=valid_ids,probabilities=p)
        write_json(status,{'status':'complete','signature':identity,
                           'artifacts':artifact_hashes(folder,exclude=('fit_status.json',))})
        return p
    except Exception as e:
        write_json(status,{'status':'failed','signature':identity,'error':str(e)});raise


def fit_and_freeze(data,fit,name,cfg,seed,folder,factory=make_model):
    """Refit on raw development X/y. No outer data argument is accepted here."""
    identity=json_hash({'dataset':data.fingerprint,'fit_ids':data.ids[fit].tolist(),
                        'model':name,'config':cfg,'seed':seed,'purpose':'full_development_refit'})
    _identity(folder,identity,name,seed);status=folder/'fit_status.json'
    if status.exists() and read_json(status).get('status')=='complete':
        verify_artifacts(folder,read_json(status)['artifacts']);return load_model(folder)
    write_json(status,{'status':'running','signature':identity})
    try:
        print(f'    {name}: refit={len(fit)}; saving model before outer prediction',flush=True)
        model=_fit(data,fit,name,cfg,seed,folder,factory)
        loaded=save_model(model,folder,data.X[fit],cfg)
        write_json(status,{'status':'complete','signature':identity,
                           'artifacts':artifact_hashes(folder,exclude=('fit_status.json',))})
        return loaded
    except Exception as e:
        write_json(status,{'status':'failed','signature':identity,'error':str(e)});raise


def build_inner_oof(data,dev,inner,cfg,outer_fold,folder,factory=make_model):
    names=cfg['experiment']['models'];status=folder/'inner_status.json'
    signature=json_hash({'dev_ids':data.ids[dev].tolist(),'config':cfg,'dataset':data.fingerprint,
                         'splits':[(a.tolist(),b.tolist()) for a,b in inner]})
    if status.exists() and read_json(status).get('status')=='complete':
        saved_status=read_json(status)
        if saved_status['signature']!=signature: raise ValueError('Inner OOF identity mismatch.')
        verify_artifacts(folder,saved_status['artifacts']);saved=load_npz(folder/'inner_oof.npz')
        if (not np.array_equal(saved['sample_ids'],data.ids[dev]) or saved['model_names'].tolist()!=names
            or saved['label_names'].tolist()!=list(LABELS) or not np.all(saved['write_counts']==1)):
            raise ValueError('Invalid saved OOF order or coverage.')
        return saved['probabilities']
    p=np.full((len(dev),len(names),3),np.nan);seen=np.zeros((len(dev),len(names)),int)
    fold_ids=np.zeros(len(dev),int);metrics=[]
    for fold,(fit,valid) in enumerate(inner,1):
        fold_ids[valid]=fold
        for j,name in enumerate(names):
            if np.any(seen[valid,j]): raise ValueError('Duplicate OOF write for sample/model.')
            q=fit_predict(data,dev[fit],dev[valid],name,cfg,fit_seed(cfg,outer_fold,fold),
                          folder/'inner'/f'fold_{fold:02}'/name,factory)
            p[valid,j]=q;seen[valid,j]+=1
            for row in metric_rows(evaluate(data.y[dev[valid]],q,cfg['experiment']['threshold']),name,outer_fold):
                metrics.append({'inner_fold':fold,**row})
    if not np.all(seen==1) or not np.isfinite(p).all(): raise ValueError('Incomplete inner OOF coverage.')
    for j,name in enumerate(names):
        validate_probabilities(p[:,j],len(dev))
        for row in metric_rows(evaluate(data.y[dev],p[:,j],cfg['experiment']['threshold']),name,outer_fold):
            metrics.append({'inner_fold':'pooled',**row})
    save_npz(folder/'inner_oof.npz',sample_ids=data.ids[dev],y=data.y[dev],probabilities=p,
             model_names=np.asarray(names),label_names=np.asarray(LABELS),inner_fold=fold_ids,write_counts=seen)
    write_csv(folder/'single_metrics.csv',metrics)
    hashes={f:sha256(folder/f) for f in ['inner_oof.npz','single_metrics.csv']}
    hashes.update({'inner/'+name:digest for name,digest in artifact_hashes(folder/'inner').items()})
    write_json(status,{'status':'complete','signature':signature,'write_counts_all_one':True,
        'artifacts':hashes})
    return p
