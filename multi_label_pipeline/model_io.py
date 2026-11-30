"""Persist refit inference artifacts and verify learned state before/after predict."""
import hashlib
import json
import tempfile
from importlib import import_module
from pathlib import Path
import joblib
import numpy as np
from .storage import write_json,read_json,sha256,artifact_hashes
from .metrics import validate_probabilities


def dump_joblib(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');joblib.dump(value,tmp);tmp.replace(path)


def verify_bundle(folder):
    info=read_json(Path(folder)/'bundle.json')
    for path,digest in info['files'].items():
        target=Path(folder)/path
        if not target.is_file() or sha256(target)!=digest: raise ValueError('Model artifact changed: '+str(target))
    return info


def state_fingerprint(model):
    """Only learned state, excluding prediction caches, device and train/eval flag."""
    from .models.neural import NeuralModel
    if isinstance(model,NeuralModel):
        h=hashlib.sha256()
        for key,value in sorted(model.estimator_.state_dict().items()):
            a=value.detach().cpu().contiguous().numpy()
            h.update(key.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
        h.update(semantic_hash(model.scaler_).encode())
        return h.hexdigest()
    if hasattr(model,'estimator_'):
        return semantic_hash((model.estimator_,getattr(model,'scaler_',None)))
    # Synthetic test adapters must also have stable state; no dynamically nested classes.
    return semantic_hash(model)


def semantic_hash(value):
    """Hash numerical content, not pickle memoization, array strides or padding."""
    digest=hashlib.sha256()
    def add(v):
        if isinstance(v,Path): return add(str(v))
        if isinstance(v,np.generic): return add(v.item())
        if v is None or isinstance(v,(str,bool,int,float)):
            digest.update((type(v).__name__+':'+repr(v)+';').encode());return
        if isinstance(v,(bytes,bytearray)):
            digest.update(('bytes:'+str(len(v))+':').encode());digest.update(bytes(v));return
        if isinstance(v,np.ndarray):
            add(('array',v.shape,str(v.dtype)))
            if v.dtype.names:
                for name in v.dtype.names: add((name,v[name]))
            elif v.dtype.hasobject:
                add(v.tolist())
            else: digest.update(np.ascontiguousarray(v).tobytes())
            digest.update(b':array_end;')
            return
        if isinstance(v,dict):
            digest.update(b'dict:')
            for key in sorted(v,key=repr): add(key);add(v[key])
            digest.update(b':dict_end;')
            return
        if isinstance(v,(tuple,list,set)):
            digest.update((type(v).__name__+':').encode())
            for item in sorted(v,key=repr) if isinstance(v,set) else v: add(item)
            digest.update(b':sequence_end;')
            return
        add(type(v).__module__+'.'+type(v).__name__)
        if hasattr(v,'get_all_params') and v.is_fitted():
            # JSON captures tree splits, leaves, scale/bias and metadata; canonical
            # traversal avoids ordering differences in CatBoost binary serialization.
            with tempfile.TemporaryDirectory(prefix='research825-state-') as tmp:
                path=Path(tmp)/'model.json';v.save_model(str(path),format='json')
                add(json.loads(path.read_text()))
        elif hasattr(v,'get_booster'): add(v.get_booster().save_raw(raw_format='ubj'))
        elif hasattr(v,'booster_'): add(v.booster_.model_to_string())
        elif hasattr(v,'tree_'): add(v.tree_.__getstate__());add(v.classes_)
        elif hasattr(v,'get_params'):
            add(v.get_params(deep=False))
            add({k:x for k,x in vars(v).items() if k.endswith('_')})
        elif hasattr(v,'__dict__'): add(vars(v))
        else: raise TypeError('Unsupported learned-state value: '+type(v).__name__)
    add(value);return digest.hexdigest()


def load_model(folder):
    folder=Path(folder);info=verify_bundle(folder)
    if info['kind']=='torch_state_dict':
        import torch
        from .models.neural import NeuralModel
        record=read_json(folder/'model.json')
        model=NeuralModel(record['name'],record['config'],record['seed'])
        model.device_=torch.device(record['device'])
        model.scaler_=joblib.load(folder/'preprocessor.joblib')
        model.estimator_=import_module('.models.'+model.name,__package__).build_network(
            model.cfg['model_params'][model.name]['architecture']).to(model.device_)
        model.estimator_.load_state_dict(torch.load(folder/'weights.pt',map_location=model.device_,weights_only=True))
        model.estimator_.eval();model.details_=read_json(folder/'training.json')
    else:
        model=joblib.load(folder/'model.joblib')
    if state_fingerprint(model)!=info['learned_state']: raise ValueError('Reloaded learned parameters differ.')
    return model


def save_model(model,folder,probe_X,cfg):
    """Probe is strictly training data, never the outer validation partition."""
    from .models.neural import NeuralModel
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    before=state_fingerprint(model)
    if isinstance(model,NeuralModel):
        import torch
        tmp=folder/'weights.pt.tmp'
        torch.save({k:v.detach().cpu() for k,v in model.estimator_.state_dict().items()},tmp)
        tmp.replace(folder/'weights.pt')
        dump_joblib(model.scaler_,folder/'preprocessor.joblib')
        write_json(folder/'model.json',{'name':model.name,'config':model.cfg,'seed':model.seed,
                   'device':str(model.device_),'format':'state_dict; inference only; eval mode'})
        kind='torch_state_dict'
    else:
        dump_joblib(model,folder/'model.joblib')
        dump_joblib(getattr(model,'scaler_',None),folder/'preprocessor.joblib')
        kind='joblib'
    files={str(p.relative_to(folder)):sha256(p) for p in folder.iterdir()
           if p.name in ['weights.pt','model.json','model.joblib','preprocessor.joblib','training.json']}
    write_json(folder/'bundle.json',{'kind':kind,'learned_state':before,'files':files})
    loaded=load_model(folder)
    n=min(len(probe_X),cfg['artifacts']['probe_size']);probe_X=probe_X[:n]
    p=validate_probabilities(model.predict_proba(probe_X),n)
    q=validate_probabilities(loaded.predict_proba(probe_X),n)
    if state_fingerprint(model)!=before or state_fingerprint(loaded)!=before:
        raise ValueError('Prediction changed learned model parameters.')
    if not np.allclose(p,q,atol=cfg['artifacts']['prediction_atol'],rtol=cfg['artifacts']['prediction_rtol']):
        raise ValueError('Reloaded predictions differ from the fitted model.')
    write_json(folder/'reload_check.json',{'passed':True,'probe_rows':n,'probe_partition':'fit_only',
        'max_absolute_difference':float(np.max(np.abs(p-q))),
        'atol':cfg['artifacts']['prediction_atol'],'rtol':cfg['artifacts']['prediction_rtol'],
        'learned_state_before':before,'learned_state_after':state_fingerprint(loaded)})
    return loaded
