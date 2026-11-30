"""Prespecified auxiliary length/source analyses; never change A/B/C selection."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from . import LABELS,METHODS
from .config import fit_seed
from .data import load_dataset
from .models import check_dependencies
from .metrics import evaluate,metric_rows,aggregate_folds
from .oof import fit_and_freeze,verify_artifacts
from .model_io import state_fingerprint
from .splits import read_split
from .storage import (read_json,write_json,write_csv,load_npz,save_npz,sha256,
                      json_hash,code_hash,RunLock,artifact_hashes,save_figure)
from .workflow import library_versions,check_complete


def _source_groups(data):
    groups={}
    for label in LABELS:
        index=np.asarray([i for i,r in enumerate(data.records) if r.get('source_rows_'+label)],int)
        if len(index): groups[label]=index
    if not groups:
        for source in sorted({r['source_files'] for r in data.records}):
            groups[source]=np.asarray([i for i,r in enumerate(data.records) if r['source_files']==source],int)
    return groups


def length_summary(data,folder):
    lengths=np.asarray([r['length'] for r in data.records],float);rows=[]
    groups={f'{label}_registered_positive':np.where(data.y[:,j]==1)[0] for j,label in enumerate(LABELS)}
    groups.update({f'source_{k}':v for k,v in _source_groups(data).items()})
    for name,index in groups.items():
        v=lengths[index];q=np.percentile(v,[0,25,50,75,100])
        rows.append({'group':name,'samples':len(v),'mean':float(v.mean()),'sd':float(v.std(ddof=1)) if len(v)>1 else None,
                     **dict(zip(['min','q25','median','q75','max'],q.tolist()))})
    write_csv(folder/'length_distribution.csv',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    ax.boxplot([lengths[data.y[:,j]==1] for j in range(3)],tick_labels=list(LABELS),showfliers=False)
    ax.set(ylabel='Peptide length (residues)',title='Registered-positive length distributions (overlap allowed)')
    fig.tight_layout();save_figure(fig,folder/'length_distribution.png',dpi=170);plt.close(fig)
    return lengths


def length_only(data,outer,cfg,settings,folder):
    """Fixed LR baseline using one log-length feature and the exact same outer IDs."""
    if settings['length_feature']!='log1p_length' or settings['threshold']!=.5:
        raise ValueError('Use the prespecified log-length baseline and threshold=0.5.')
    baseline=copy.deepcopy(cfg)
    baseline['model_params']['lr']=settings['lr'];baseline['training']['standard_scaler']=settings['standard_scaler']
    lengths=np.log1p([r['length'] for r in data.records]).astype(np.float32).reshape(-1,1)
    length_data=SimpleNamespace(X=lengths,y=data.y,ids=data.ids,
        fingerprint=json_hash({'dataset':data.fingerprint,'baseline':settings}))
    rows=[];pooled=np.full((len(data.y),3),np.nan);seen=np.zeros(len(data.y),int)
    for fold,(dev,test) in enumerate(outer,1):
        sub=folder/'length_only'/f'outer_{fold:02}'
        model=fit_and_freeze(length_data,dev,'lr',baseline,fit_seed(cfg,fold),sub/'model')
        before=state_fingerprint(model);prob=model.predict_proba(lengths[test])
        if before!=state_fingerprint(model): raise ValueError('Length model changed during outer inference.')
        pooled[test]=prob;seen[test]+=1
        save_npz(sub/'predictions.npz',sample_ids=data.ids[test],y=data.y[test],probabilities=prob)
        current=metric_rows(evaluate(data.y[test],prob,.5),'length_only_lr',fold)
        write_csv(sub/'metrics.csv',current);rows.extend(current)
    if not np.all(seen==1): raise ValueError('Incomplete length-only outer OOF.')
    write_csv(folder/'length_only/fold_metrics.csv',rows)
    write_csv(folder/'length_only/mean_sd.csv',aggregate_folds(rows))
    write_csv(folder/'length_only/outer_oof_metrics.csv',metric_rows(evaluate(data.y,pooled,.5),'length_only_lr','pooled'))
    save_npz(folder/'length_only/outer_oof.npz',sample_ids=data.ids,y=data.y,probabilities=pooled,label_names=np.asarray(LABELS))


def source_evaluation(run_folder,data,cfg,folder):
    """Overlapping source-membership strata, with undefined metrics retained as NA."""
    from .report import aggregate_all_folds
    for fold in range(1,cfg['experiment']['outer_folds']+1):
        if not check_complete(run_folder/f'outer_{fold:02}'): raise ValueError('Source evaluation requires all main outer folds to be complete.')
    aggregate_all_folds(run_folder,data,cfg)
    saved=load_npz(run_folder/'summary/outer_oof.npz')
    if not np.array_equal(saved['sample_ids'],data.ids): raise ValueError('Source evaluation ID order differs.')
    rows=[];pooled=[];counts=[]
    for group,index in _source_groups(data).items():
        for fold in range(1,cfg['experiment']['outer_folds']+1):
            take=index[saved['outer_fold'][index]==fold]
            counts.append({'source_group':group,'outer_fold':fold,'samples':len(take)})
            if not len(take): continue
            probabilities=[*[(m,saved['probabilities'][take,j]) for j,m in enumerate(METHODS)],
                *[(f'base_{m}',saved['base_probabilities'][take,j]) for j,m in enumerate(cfg['experiment']['models'])]]
            for method,prob in probabilities:
                rows.extend({'source_group':group,**r} for r in metric_rows(evaluate(data.y[take],prob,.5),method,fold))
        for j,method in enumerate(METHODS):
            pooled.extend({'source_group':group,**r} for r in metric_rows(evaluate(data.y[index],saved['probabilities'][index,j],.5),method,'pooled'))
    means=[]
    for group in _source_groups(data):
        means.extend({'source_group':group,**r} for r in aggregate_folds([r for r in rows if r['source_group']==group]))
    write_csv(folder/'source_groups/fold_metrics.csv',rows)
    write_csv(folder/'source_groups/mean_sd.csv',means)
    write_csv(folder/'source_groups/pooled_metrics.csv',pooled)
    write_csv(folder/'source_groups/counts.csv',counts)


def run_diagnostics(run_folder,root,settings_path,output,tasks=('length','sources')):
    run_folder,root,output=Path(run_folder),Path(root),Path(output)
    cfg=read_json(run_folder/'config.json');manifest=read_json(run_folder/'manifest.json');data=load_dataset(cfg)
    if data.fingerprint!=manifest['identity']['dataset']: raise ValueError('Main experiment input changed.')
    verify_artifacts(run_folder,manifest['frozen_artifacts'])
    settings=yaml.safe_load(Path(settings_path).read_text())
    identity={'dataset':data.fingerprint,'main_identity':manifest['identity'],'settings':settings,'tasks':list(tasks),
              'code':code_hash(root),'versions':library_versions()}
    with RunLock(output):
        marker=output/'manifest.json';signature=json_hash(identity)
        if marker.exists() and read_json(marker)['signature']!=signature: raise ValueError('Auxiliary analysis changed; choose a new analysis-id.')
        if not marker.exists(): write_json(marker,{'signature':signature,'identity':identity})
        if (output/'status.json').exists() and read_json(output/'status.json').get('status')=='complete':
            verify_artifacts(output,read_json(output/'status.json')['artifacts']);return output
        write_json(output/'status.json',{'status':'running'})
        try:
            outer=read_split(run_folder/'splits/outer.csv',data.ids,data.y,cfg['experiment']['outer_folds'],'outer_fold')
            length_summary(data,output)
            if 'length' in tasks:
                check_dependencies(['lr']);length_only(data,outer,cfg,settings,output)
            if 'sources' in tasks: source_evaluation(run_folder,data,cfg,output)
            write_json(output/'interpretation.json',{'role':'Supplemental only; cannot alter A/B/C selection or hyperparameters.',
                'length':'Fixed one-feature log1p(length) LR, identical outer IDs; no model selection.',
                'sources':'Groups may overlap and source membership helped define labels; results are descriptive, not external validation.',
                'zeros':'Unknown/unregistered activities included; subgroup AUC/AP may be undefined.'})
            write_json(output/'status.json',{'status':'complete','artifacts':artifact_hashes(output,exclude=('status.json','.run.lock'))})
        except Exception as error:
            write_json(output/'status.json',{'status':'failed','error':str(error)});raise
    return output
