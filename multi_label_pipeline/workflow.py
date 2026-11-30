"""Select on inner OOF, freeze all nine saved refits, then predict outer X once."""
from datetime import datetime,timezone
import importlib.metadata
import platform
from pathlib import Path
import sys
import numpy as np
import joblib
import yaml
from . import LABELS,METHODS
from .config import inner_seed,fit_seed,validate_config
from .data import load_dataset
from .splits import save_splits,read_split,dataset_groups,assert_group_disjoint
from .storage import (write_json,read_json,write_csv,save_npz,sha256,json_hash,code_hash,RunLock,artifact_hashes,write_bytes)
from .models import make_model
from .model_io import dump_joblib,load_model,state_fingerprint
from .oof import build_inner_oof,fit_and_freeze,verify_artifacts
from .ensemble import rank_subsets,select_candidates,average,LabelwiseStacker,SELECTION_RULE
from .metrics import evaluate,metric_rows,validate_probabilities


def library_versions():
    versions={}
    for name in ['numpy','scikit-learn','iterative-stratification','PyYAML','joblib','torch','lightgbm','catboost','xgboost','matplotlib','openpyxl']:
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    return versions


def prepare(folder,data,cfg,root,config_path):
    identity={'schema':2,'dataset':data.fingerprint,'config':json_hash(cfg),'code':code_hash(root)}
    manifest=folder/'manifest.json'
    if manifest.exists():
        saved=read_json(manifest)
        if saved['identity']!=identity: raise ValueError('Input, features, config or code changed. Use a new run_id.')
        verify_artifacts(folder,saved['frozen_artifacts'])
    else:
        if any(p.name!='.run.lock' for p in folder.iterdir()): raise ValueError('Incomplete run initialization; use a new run_id.')
        write_json(folder/'config.json',cfg)
        write_bytes(folder/'config.yaml',yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False).encode())
        write_bytes(folder/'config_source.yaml',Path(config_path).read_bytes())
        write_json(folder/'model_parameters.json',cfg['model_params'])
        write_csv(folder/'dataset.csv',data.records)
        write_csv(folder/'excluded_sequences.csv',data.excluded,fields=list(dict.fromkeys(k for r in data.excluded for k in r)) or ['sequence','reason'])
        write_json(folder/'data_audit.json',data.audit);save_splits(folder,data,cfg)
        frozen=[folder/p for p in ['config.json','config.yaml','config_source.yaml','model_parameters.json','dataset.csv',
                'excluded_sequences.csv','data_audit.json','splits/outer.csv','splits/split_counts.csv']]
        frozen+=sorted(folder.glob('outer_*/inner_splits.csv'))
        write_json(manifest,{'identity':identity,'created_at':datetime.now(timezone.utc).isoformat(),
            'source_hashes':data.hashes,'versions':library_versions(),'label_names':list(LABELS),
            'model_names':cfg['experiment']['models'],'fixed_extra_holdout':False,'selection_rule':SELECTION_RULE,
            'validation':'cluster_disjoint_supplemental' if cfg['data'].get('cluster_csv') else 'iterative_stratified_outer10_inner5',
            'cluster_method':cfg['data'].get('cluster_method'),'prediction_threshold':.5,'zero_division':0,
            'undefined_auc_ap':'NA if either registered class is absent; do not fill with zero',
            'parameter_policy':'All public constructor keys are declared; null means explicit library auto. Resolved engine settings are saved in training.json before outer prediction.',
            'frozen_artifacts':{str(p.relative_to(folder)):sha256(p) for p in frozen}})
    outer=read_split(folder/'splits/outer.csv',data.ids,data.y,cfg['experiment']['outer_folds'],'outer_fold')
    groups=dataset_groups(data)
    if groups is not None: assert_group_disjoint(outer,groups)
    for k,(dev,test) in enumerate(outer,1):
        inner=read_split(folder/f'outer_{k:02}/inner_splits.csv',data.ids[dev],data.y[dev],cfg['experiment']['inner_folds'],'inner_fold')
        if groups is not None: assert_group_disjoint(inner,groups[dev])
    return outer


def check_complete(folder):
    if not (folder/'status.json').exists(): return False
    status=read_json(folder/'status.json')
    if status.get('status')!='complete': return False
    verify_artifacts(folder,status['artifacts']);return True


def _selection_and_meta(data,dev,p,fold,cfg,folder):
    status=folder/'selection_status.json';names=cfg['experiment']['models'];threshold=cfg['experiment']['threshold']
    signature=json_hash({'inner_oof':sha256(folder/'inner_oof.npz'),'meta':cfg['meta_lr'],
                         'model_names':names,'threshold':threshold,'seed':inner_seed(cfg,fold)})
    if status.exists() and read_json(status).get('status')=='complete':
        cached=read_json(status)
        if cached['signature']!=signature: raise ValueError('Selection identity mismatch.')
        verify_artifacts(folder,cached['artifacts'])
        return read_json(folder/'selection.json'),joblib.load(folder/'meta/meta_lr.joblib')
    ranking=rank_subsets(p,data.y[dev],names,threshold);write_csv(folder/'ranking.csv',ranking)
    single,subset=select_candidates(ranking);columns=[names.index(n) for n in subset]
    meta=LabelwiseStacker(cfg['meta_lr'],inner_seed(cfg,fold)).fit(p[:,columns],data.y[dev],subset)
    destination=folder/'meta';destination.mkdir(exist_ok=True)
    dump_joblib(meta,destination/'meta_lr.joblib')
    for label,model in zip(LABELS,meta.estimators_): dump_joblib(model,destination/(label+'.joblib'))
    coeff=[]
    for record in meta.coefficients():
        for j,(name,value) in enumerate(zip(subset,record['coef'])):
            coeff.append({'outer_fold':fold,'label':record['label'],'feature_index':j,'model':name,
                          'coefficient':value,'intercept':record['intercept']})
    write_csv(destination/'meta_coeff.csv',coeff)
    write_csv(destination/'training_ids.csv',[{'sample_id':str(s)} for s in data.ids[dev]])
    write_json(destination/'metadata.json',{'model_names':subset,'label_names':list(LABELS),
        'settings':cfg['meta_lr'],'seed':inner_seed(cfg,fold),'convergence':meta.convergence_,
        'fingerprint':meta.fingerprint(),'input':'selected columns of inner OOF, not outer Q',
        'training_ids_sha256':sha256(destination/'training_ids.csv')})
    loaded=joblib.load(destination/'meta_lr.joblib')
    probe=p[:min(16,len(p)),columns]
    difference=float(np.max(np.abs(meta.predict_proba(probe,subset)-loaded.predict_proba(probe,subset))))
    if difference>cfg['artifacts']['prediction_atol'] or loaded.fingerprint()!=meta.fingerprint():
        raise ValueError('Reloaded meta model does not match.')
    write_json(destination/'reload_check.json',{'passed':True,'max_absolute_difference':difference,'probe_partition':'development_inner_oof'})
    selection={'A':single,'S':subset,'B':subset,'C':subset,'global_best':ranking[0]['candidate'].split('+'),
        'global_best_is_single':ranking[0]['model_count']==1,'selection_rule':SELECTION_RULE,
        'model_names':names,'label_names':list(LABELS),'threshold':threshold,'meta_settings':cfg['meta_lr'],
        'meta_fingerprint':meta.fingerprint(),'meta_warnings':meta.warnings_,'outer_labels_used_for_selection':False,
        'references':{'inner_oof.npz':sha256(folder/'inner_oof.npz'),'ranking.csv':sha256(folder/'ranking.csv'),
                      'meta/meta_lr.joblib':sha256(destination/'meta_lr.joblib')}}
    write_json(folder/'selection.json',selection)
    hashes={str(path.relative_to(folder)):sha256(path) for path in destination.rglob('*') if path.is_file()}
    hashes.update({p:sha256(folder/p) for p in ['selection.json','ranking.csv']})
    write_json(status,{'status':'complete','signature':signature,'artifacts':hashes})
    return selection,loaded


def _freeze(folder,names,selection):
    path=folder/'outer_freeze.json'
    if path.exists():
        frozen=read_json(path);verify_artifacts(folder,frozen['artifacts'])
        if frozen['model_names']!=names or frozen['meta_fingerprint']!=selection['meta_fingerprint']:
            raise ValueError('Outer freeze model/meta order mismatch.')
        return frozen
    files=[folder/'selection.json',folder/'selection_status.json',folder/'ranking.csv',folder/'inner_oof.npz']
    for subfolder in ['meta','refit']: files.extend(p for p in (folder/subfolder).rglob('*') if p.is_file() and not p.name.endswith('.tmp'))
    frozen={'created_at':datetime.now(timezone.utc).isoformat(),'model_names':names,'label_names':list(LABELS),
        'threshold':selection['threshold'],'meta_fingerprint':selection['meta_fingerprint'],
        'learned_states':{n:read_json(folder/'refit'/n/'bundle.json')['learned_state'] for n in names},
        'all_models_saved_before_outer_prediction':True,
        'artifacts':{str(p.relative_to(folder)):sha256(p) for p in sorted(files)}}
    write_json(path,frozen);return frozen


def run_outer(data,dev,test,fold,cfg,folder,factory=make_model):
    if check_complete(folder):
        print(f'Outer {fold}: verified completed artifacts; skip.',flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'status.json',{'status':'running','outer_fold':fold})
    try:
        inner=read_split(folder/'inner_splits.csv',data.ids[dev],data.y[dev],cfg['experiment']['inner_folds'],'inner_fold')
        names=cfg['experiment']['models'];threshold=cfg['experiment']['threshold']
        p=build_inner_oof(data,dev,inner,cfg,fold,folder,factory)
        selection,meta=_selection_and_meta(data,dev,p,fold,cfg,folder)
        # Fit receives raw development X/y. P is used ONLY for selection and meta LR.
        for name in names:
            model=fit_and_freeze(data,dev,name,cfg,fit_seed(cfg,fold),folder/'refit'/name,factory)
            del model
        frozen=_freeze(folder,names,selection);freeze_hash=sha256(folder/'outer_freeze.json')
        verify_artifacts(folder,frozen['artifacts'])
        # All nine model checkpoints now exist. Outer labels are not passed below.
        q=np.empty((len(test),len(names),3))
        invariance=[]
        for j,name in enumerate(names):
            model=load_model(folder/'refit'/name);before=state_fingerprint(model)
            if before!=frozen['learned_states'][name]: raise ValueError('Model differs from frozen learned state.')
            q[:,j]=validate_probabilities(model.predict_proba(data.X[test]),len(test))
            after=state_fingerprint(model)
            if before!=after: raise ValueError('Outer prediction changed learned model parameters: '+name)
            invariance.append({'model':name,'before':before,'after':after,'unchanged':True});del model
        subset=selection['S'];single=selection['A'];columns=[names.index(n) for n in subset]
        before=meta.fingerprint()
        abc={'A_single':q[:,names.index(single[0])],'B_voting':average(q,names,subset),
             'C_stacking':meta.predict_proba(q[:,columns],subset)}
        if meta.fingerprint()!=before or before!=frozen['meta_fingerprint']:
            raise ValueError('Meta LR changed during outer prediction.')
        verify_artifacts(folder,frozen['artifacts'])
        if sha256(folder/'outer_freeze.json')!=freeze_hash: raise ValueError('Outer freeze record changed.')
        # First use of outer y after the selection/refit/freeze/predict sequence: evaluation.
        outer_y=data.y[test]
        save_npz(folder/'outer_predictions.npz',sample_ids=data.ids[test],sequences=data.sequences[test],y=outer_y,
            model_names=np.asarray(names),label_names=np.asarray(LABELS),base_probabilities=q,
            method_names=np.asarray(METHODS),probabilities=np.stack([abc[m] for m in METHODS],axis=1),
            predictions=np.stack([(abc[m]>=threshold).astype(int) for m in METHODS],axis=1))
        metrics=[]
        for method,prob in [*abc.items(),*[(f'base_{name}',q[:,j]) for j,name in enumerate(names)]]:
            metrics.extend(metric_rows(evaluate(outer_y,prob,threshold),method,fold))
        write_csv(folder/'metrics.csv',metrics)
        write_json(folder/'base_invariance.json',invariance)
        write_json(folder/'meta_invariance.json',{'before':before,'after':meta.fingerprint(),'unchanged':True})
        write_json(folder/'status.json',{'status':'complete','outer_fold':fold,'development_rows':len(dev),
            'outer_validation_rows':len(test),'artifacts':artifact_hashes(folder,exclude=('status.json',))})
    except Exception as e:
        write_json(folder/'status.json',{'status':'failed','outer_fold':fold,'error':str(e)});raise


def run(cfg,root,config_path,run_id,stage='run',selected_folds=None,factory=make_model):
    validate_config(cfg)
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):
        raise ValueError('run_id may contain only letters, digits, underscore and hyphen.')
    folder=Path(cfg['output_dir'])/run_id
    with RunLock(folder):
        data=load_dataset(cfg);outer=prepare(folder,data,cfg,root,config_path)
        if stage=='prepare':
            done=[k for k in range(1,len(outer)+1) if check_complete(folder/f'outer_{k:02}')]
            write_json(folder/'progress.json',{'completed_folds':done,'total_folds':len(outer),
                'complete':len(done)==len(outer),'stage':'prepared' if not done else 'verified'})
            print('Prepared and validated data/splits. No model was trained.',flush=True);return folder
        if stage=='run' and factory is make_model:
            from .models import check_dependencies,check_model_parameters
            check_dependencies(cfg['experiment']['models'])
            check_model_parameters(cfg)
        environment=folder/'training_environment.json';current=library_versions()
        if environment.exists() and read_json(environment)!=current: raise ValueError('Training library versions changed. Use a new run_id.')
        if stage=='run' and not environment.exists():
            write_json(environment,current)
            write_json(folder/'runtime.json',{'python':sys.version,'platform':platform.platform(),
                'deterministic':cfg['training']['deterministic'],'deterministic_warn_only':cfg['training']['deterministic_warn_only'],
                'requested_device':cfg['training']['device'],'outer_seed':cfg['experiment']['seed'],
                'inner_split_seed':'seed + inner_seed_stride * outer_fold',
                'base_fit_seed':'seed + 1000 * outer_fold + inner_fold (refit: inner_fold=0)'})
        folds=list(range(1,len(outer)+1)) if selected_folds is None else selected_folds
        if len(set(folds))!=len(folds) or any(f<1 or f>len(outer) for f in folds): raise ValueError('Invalid requested outer folds.')
        if stage=='run':
            for fold in folds:
                dev,test=outer[fold-1]
                print(f'Outer {fold}/{len(outer)}: development={len(dev)}, validation={len(test)}',flush=True)
                run_outer(data,dev,test,fold,cfg,folder/f'outer_{fold:02}',factory)
                done=[k for k in range(1,len(outer)+1) if check_complete(folder/f'outer_{k:02}')]
                write_json(folder/'progress.json',{'completed_folds':done,'total_folds':len(outer),'complete':len(done)==len(outer)})
        complete=[k for k in range(1,len(outer)+1) if check_complete(folder/f'outer_{k:02}')]
        if len(complete)==len(outer):
            from .report import aggregate_all_folds
            aggregate_all_folds(folder,data,cfg)
        elif stage=='report': raise ValueError('Final aggregation requires every outer fold to be complete.')
        else: print('Partial run saved. Final summary is created only after all outer folds complete.',flush=True)
    return folder
