"""Auditable, resumable fits. The trainer never receives evaluation labels."""
import numpy as np
from . import LABELS
from .models import make_model
from .metrics import validate_probabilities,evaluate,metric_rows
from .storage import (json_hash,write_json,read_json,write_csv,save_npz,load_npz,artifact_hashes,sha256)


def verify_artifacts(folder,hashes):
    for name,value in hashes.items():
        if not (folder/name).is_file() or sha256(folder/name)!=value:raise ValueError('Artifact changed: '+str(folder/name))


def fit_predict(data,fit,valid,name,cfg,seed,folder,factory=make_model):
    folder.mkdir(parents=True,exist_ok=True)
    fit_ids,valid_ids=data.ids[fit],data.ids[valid]
    if set(fit_ids)&set(valid_ids):raise ValueError('Fit/evaluation ID leakage.')
    identity=json_hash({'dataset':data.fingerprint,'fit_ids':fit_ids.tolist(),'eval_ids':valid_ids.tolist(),
                        'model':name,'config':cfg,'seed':seed})
    identity_path=folder/'identity.json'
    if identity_path.exists() and read_json(identity_path)['signature']!=identity:raise ValueError('Fit cache identity mismatch.')
    if not identity_path.exists():write_json(identity_path,{'signature':identity,'model':name,'seed':seed})
    status=folder/'fit_status.json'
    if status.exists() and read_json(status).get('status')=='complete':
        verify_artifacts(folder,read_json(status)['artifacts'])
        saved=load_npz(folder/'predictions.npz')
        if not np.array_equal(saved['sample_ids'],valid_ids):raise ValueError('Cached prediction ID order mismatch.')
        return validate_probabilities(saved['probabilities'],len(valid))
    write_json(status,{'status':'running','signature':identity})
    try:
        print(f'    {name}: fit={len(fit)} predict={len(valid)} seed={seed}',flush=True)
        model=factory(name,cfg,seed)
        model.fit(data.X[fit],data.y[fit],sample_ids=fit_ids.copy())
        p=validate_probabilities(model.predict_proba(data.X[valid]),len(valid))
        write_csv(folder/'training_ids.csv',[{'sample_id':str(s)} for s in fit_ids])
        write_json(folder/'training.json',model.details_)
        if hasattr(model,'history_'):write_csv(folder/'history.csv',model.history_)
        if hasattr(model,'internal_split_'):
            a,b=model.internal_split_
            training_set=set(a)
            write_csv(folder/'internal_split.csv',[{'sample_id':str(fit_ids[i]),'split':'fit' if i in training_set else 'early_stopping'}
                                                    for i in range(len(fit))])
        save_npz(folder/'predictions.npz',sample_ids=valid_ids,probabilities=p)
        write_json(status,{'status':'complete','signature':identity,
                           'artifacts':artifact_hashes(folder,exclude=('fit_status.json',))})
        return p
    except Exception as e:
        write_json(status,{'status':'failed','signature':identity,'error':str(e)})
        raise


def build_inner_oof(data,dev,inner,cfg,outer_fold,folder,factory=make_model):
    names=cfg['experiment']['models'];p=np.full((len(dev),len(names),3),np.nan)
    seen=np.zeros(len(dev),int);fold_ids=np.zeros(len(dev),int);metrics=[]
    seed=cfg['experiment']['seed']+cfg['experiment']['inner_seed_stride']*outer_fold
    for fold,(fit,valid) in enumerate(inner,1):
        seen[valid]+=1;fold_ids[valid]=fold
        for j,name in enumerate(names):
            q=fit_predict(data,dev[fit],dev[valid],name,cfg,seed+fold,
                          folder/'inner'/f'fold_{fold:02}'/name,factory)
            p[valid,j]=q
            for row in metric_rows(evaluate(data.y[dev[valid]],q,cfg['experiment']['threshold']),name,outer_fold):
                metrics.append({'inner_fold':fold,**row})
    if not np.all(seen==1) or not np.isfinite(p).all():raise ValueError('Incomplete inner OOF coverage.')
    for j,name in enumerate(names):
        for row in metric_rows(evaluate(data.y[dev],p[:,j],cfg['experiment']['threshold']),name,outer_fold):
            metrics.append({'inner_fold':'pooled',**row})
    save_npz(folder/'inner_oof.npz',sample_ids=data.ids[dev],y=data.y[dev],probabilities=p,
             model_names=np.asarray(names),label_names=np.asarray(LABELS),inner_fold=fold_ids)
    write_csv(folder/'single_metrics.csv',metrics)
    return p
