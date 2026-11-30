"""No fixed holdout, no top-10 final selection: report all prespecified A/B/C procedures."""
from datetime import datetime,timezone
import importlib.metadata
from pathlib import Path
import shutil
import numpy as np
import joblib
from . import LABELS,METHODS
from .config import inner_seed
from .data import load_dataset
from .splits import save_splits,read_split
from .storage import (write_json,read_json,write_csv,save_npz,load_npz,sha256,json_hash,code_hash,RunLock,artifact_hashes)
from .models import make_model
from .oof import build_inner_oof,fit_predict,verify_artifacts
from .ensemble import rank_subsets,select_candidates,average,LabelwiseStacker,SELECTION_RULE
from .metrics import evaluate,metric_rows


def library_versions():
    versions={}
    for name in ['numpy','scikit-learn','iterative-stratification','PyYAML','joblib','torch','lightgbm','catboost','xgboost','matplotlib','openpyxl']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    return versions


def prepare(folder,data,cfg,root,config_path):
    identity={'schema':1,'dataset':data.fingerprint,'config':json_hash(cfg),'code':code_hash(root)}
    manifest=folder/'manifest.json'
    if manifest.exists():
        saved=read_json(manifest)
        if saved['identity']!=identity:raise ValueError('Input, features, config or code changed. Use a new run_id.')
        verify_artifacts(folder,saved['frozen_artifacts'])
    else:
        if any(p.name != '.run.lock' for p in folder.iterdir()):raise ValueError('Incomplete run initialization; use a new run_id.')
        write_json(folder/'config.json',cfg)
        shutil.copy2(config_path,folder/'config.yaml')
        write_csv(folder/'dataset.csv',data.records)
        write_csv(folder/'excluded_sequences.csv',data.excluded,fields=list(dict.fromkeys(k for r in data.excluded for k in r)) or ['sequence','reason'])
        write_json(folder/'data_audit.json',data.audit)
        save_splits(folder,data,cfg)
        frozen=[folder/'config.json',folder/'config.yaml',folder/'dataset.csv',folder/'excluded_sequences.csv',
                folder/'data_audit.json',folder/'splits/outer.csv',*sorted(folder.glob('outer_*/inner_splits.csv'))]
        write_json(manifest,{'identity':identity,'created_at':datetime.now(timezone.utc).isoformat(),
                            'source_hashes':data.hashes,'versions':library_versions(),'label_names':list(LABELS),
                            'model_names':cfg['experiment']['models'],
                            'fixed_extra_holdout':False,'selection_rule':SELECTION_RULE,
                            'prediction_threshold':.5,'zero_division':0,
                            'undefined_auc_ap':'NA if either registered class is absent; do not fill with zero',
                            'frozen_artifacts':{str(p.relative_to(folder)):sha256(p) for p in frozen}})
    outer=read_split(folder/'splits/outer.csv',data.ids,data.y,cfg['experiment']['outer_folds'],'outer_fold')
    # Validate all frozen inner partitions before any training.
    for k,(dev,test) in enumerate(outer,1):
        read_split(folder/f'outer_{k:02}/inner_splits.csv',data.ids[dev],data.y[dev],cfg['experiment']['inner_folds'],'inner_fold')
    return outer


def check_complete(folder):
    if not (folder/'status.json').exists():return False
    status=read_json(folder/'status.json')
    if status.get('status')!='complete':return False
    verify_artifacts(folder,status['artifacts'])
    return True


def run_outer(data,dev,test,fold,cfg,folder,factory=make_model):
    if check_complete(folder):
        print(f'Outer {fold}: verified completed artifacts; skip.',flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'status.json',{'status':'running','outer_fold':fold})
    try:
        inner=read_split(folder/'inner_splits.csv',data.ids[dev],data.y[dev],cfg['experiment']['inner_folds'],'inner_fold')
        names=cfg['experiment']['models'];threshold=cfg['experiment']['threshold']
        p=build_inner_oof(data,dev,inner,cfg,fold,folder,factory)
        ranking=rank_subsets(p,data.y[dev],names,threshold);write_csv(folder/'ranking.csv',ranking)
        single,subset=select_candidates(ranking);columns=[names.index(n) for n in subset]
        meta=LabelwiseStacker(cfg['meta_lr'],inner_seed(cfg,fold)).fit(p[:,columns],data.y[dev],subset)
        before=meta.fingerprint()
        temporary=folder/'meta_lr.tmp.joblib';joblib.dump(meta,temporary);temporary.replace(folder/'meta_lr.joblib')
        coeff=[]
        for record in meta.coefficients():
            for j,(name,value) in enumerate(zip(subset,record['coef'])):
                coeff.append({'outer_fold':fold,'label':record['label'],'feature_index':j,'model':name,
                              'coefficient':value,'intercept':record['intercept']})
        write_csv(folder/'meta_coeff.csv',coeff)
        selection={'A':single,'S':subset,'B':subset,'C':subset,'global_best':ranking[0]['candidate'].split('+'),
                   'global_best_is_single':ranking[0]['model_count']==1,'selection_rule':SELECTION_RULE,
                   'threshold':threshold,'meta_settings':cfg['meta_lr'],'meta_fingerprint':before,
                   'meta_warnings':meta.warnings_,'outer_labels_used_for_selection':False,
                   'references':{'inner_oof.npz':sha256(folder/'inner_oof.npz'),'ranking.csv':sha256(folder/'ranking.csv'),
                                 'meta_lr.joblib':sha256(folder/'meta_lr.joblib')}}
        write_json(folder/'selection.json',selection)
        # Reload the persisted meta estimator before predicting; it is never fit again.
        meta=joblib.load(folder/'meta_lr.joblib')
        if meta.fingerprint()!=before:raise ValueError('Saved meta coefficients mismatch.')
        q=np.empty((len(test),len(names),3))
        for j,name in enumerate(names):
            q[:,j]=fit_predict(data,dev,test,name,cfg,cfg['experiment']['seed']+fold,folder/'refit'/name,factory)
        abc={'A_single':q[:,names.index(single[0])], 'B_voting':average(q,names,subset),
             'C_stacking':meta.predict_proba(q[:,columns],subset)}
        if meta.fingerprint()!=before or sha256(folder/'meta_lr.joblib')!=selection['references']['meta_lr.joblib']:
            raise ValueError('Meta LR was changed during outer prediction.')
        save_npz(folder/'outer_predictions.npz',sample_ids=data.ids[test],sequences=data.sequences[test],y=data.y[test],
                 model_names=np.asarray(names),label_names=np.asarray(LABELS),base_probabilities=q,
                 method_names=np.asarray(METHODS),probabilities=np.stack([abc[m] for m in METHODS],axis=1),
                 predictions=np.stack([(abc[m]>=threshold).astype(int) for m in METHODS],axis=1))
        metrics=[]
        for method,prob in [*abc.items(),*[(f'base_{name}',q[:,j]) for j,name in enumerate(names)]]:
            metrics.extend(metric_rows(evaluate(data.y[test],prob,threshold),method,fold))
        write_csv(folder/'metrics.csv',metrics)
        write_json(folder/'meta_invariance.json',{'before':before,'after':meta.fingerprint(),'unchanged':True})
        write_json(folder/'status.json',{'status':'complete','outer_fold':fold,'development_rows':len(dev),
                   'outer_validation_rows':len(test),'artifacts':artifact_hashes(folder,exclude=('status.json',))})
    except Exception as e:
        write_json(folder/'status.json',{'status':'failed','outer_fold':fold,'error':str(e)})
        raise


def run(cfg,root,config_path,run_id,stage='run',selected_folds=None,factory=make_model):
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):
        raise ValueError('run_id may contain only letters, digits, underscore and hyphen.')
    folder=Path(cfg['output_dir'])/run_id
    with RunLock(folder):
        # Initialization may only see the lock; it is not an experimental artifact.
        data=load_dataset(cfg)
        outer=prepare(folder,data,cfg,root,config_path)
        print(f'Run {folder}: N={len(data.y)}, outer={len(outer)}, inner={cfg["experiment"]["inner_folds"]}',flush=True)
        if stage=='prepare':return folder
        if stage=='run' and factory is make_model:
            from .models import check_dependencies
            check_dependencies(cfg['experiment']['models'])
        if stage=='run':
            environment=folder/'training_environment.json';current=library_versions()
            if environment.exists() and read_json(environment)!=current:
                raise ValueError('Training library versions changed. Use a new run_id.')
            if not environment.exists():write_json(environment,current)
        folds=list(range(1,len(outer)+1)) if selected_folds is None else selected_folds
        if len(set(folds))!=len(folds) or any(f<1 or f>len(outer) for f in folds):raise ValueError('Invalid requested outer folds.')
        if stage=='run':
            for fold in folds:
                dev,test=outer[fold-1]
                print(f'Outer {fold}/{len(outer)}: development={len(dev)}, validation={len(test)}',flush=True)
                run_outer(data,dev,test,fold,cfg,folder/f'outer_{fold:02}',factory)
        complete=[k for k in range(1,len(outer)+1) if check_complete(folder/f'outer_{k:02}')]
        write_json(folder/'progress.json',{'completed_folds':complete,'total_folds':len(outer),
                                         'complete':len(complete)==len(outer)})
        if len(complete)==len(outer):
            from .report import aggregate_all_folds
            aggregate_all_folds(folder,data,cfg)
        elif stage=='report':raise ValueError('Final aggregation requires every outer fold to be complete.')
        else:print('Partial run saved. Final summary is created only after all outer folds complete.',flush=True)
    return folder
