"""Aggregate all outer folds without selecting a winner from outer test scores."""
from collections import Counter
from itertools import combinations
import numpy as np
from . import LABELS,METHODS
from .storage import read_csv,read_json,write_csv,write_json,save_npz,load_npz
from .metrics import evaluate,metric_rows,aggregate_folds,paired_deltas


def _correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else None


def diversity(y,p,names,threshold):
    output=[]
    for j,label in enumerate(LABELS):
        for a,b in combinations(range(len(names)),2):
            pa,pb=p[:,a,j],p[:,b,j]
            ea=(pa>=threshold)!=y[:,j];eb=(pb>=threshold)!=y[:,j]
            both=int((ea&eb).sum());union=int((ea|eb).sum())
            output.append({'label':label,'model_a':names[a],'model_b':names[b],
                           'probability_correlation':_correlation(pa,pb),
                           'error_correlation':_correlation(ea.astype(float),eb.astype(float)),
                           'error_agreement':float((ea==eb).mean()),'both_wrong':both,
                           'error_union':union,'error_jaccard':both/union if union else 0.,
                           'prediction_disagreement':float(((pa>=threshold)!=(pb>=threshold)).mean())})
    return output


def _plots(folder,means,paired,frequencies,y,probabilities):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve,precision_recall_curve
    values=[next(r for r in means if r['method']==m and r['scope']=='overall' and r['metric']=='f1_macro') for m in METHODS]
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(['A Single','B Voting','C Stacking'],[v['mean'] for v in values],
           yerr=[v['sd'] or 0 for v in values],capsize=5)
    ax.set(ylabel='Macro F1',ylim=(0,1),title='Outer fold mean and sample SD')
    fig.tight_layout();fig.savefig(folder/'macro_f1_mean_sd.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for k,name in enumerate(['B_minus_A','C_minus_B']):
        rows=[r for r in paired if r['comparison']==name and r['scope']=='overall' and r['metric']=='f1_macro']
        ax.scatter([k]*len(rows),[r['delta'] for r in rows],label=name)
        ax.plot([k-.15,k+.15],[np.mean([r['delta'] for r in rows])]*2,color='black')
    ax.axhline(0,color='gray',linestyle='--');ax.set(xticks=[0,1],xticklabels=['Voting minus Single','Stacking minus Voting'],ylabel='Macro F1 difference',title='Paired differences on the same outer fold')
    fig.tight_layout();fig.savefig(folder/'paired_macro_f1.png',dpi=170);plt.close(fig)
    names=[r['candidate'] for r in frequencies if r['role']=='B_and_C' and r['kind']=='model_inclusion']
    v=[r['count'] for r in frequencies if r['role']=='B_and_C' and r['kind']=='model_inclusion']
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(names,v)
    ax.set(ylabel='Outer folds selecting the model',title='Inner-selected voting / stacking subset membership')
    fig.tight_layout();fig.savefig(folder/'selection_frequency.png',dpi=170);plt.close(fig)
    single=[r for r in means if r['method'].startswith('base_') and r['scope']=='overall' and r['metric']=='f1_macro']
    fig,ax=plt.subplots(figsize=(9,4))
    ax.bar([r['method'][5:] for r in single],[r['mean'] for r in single],yerr=[r['sd'] or 0 for r in single],capsize=3)
    ax.set(ylabel='Macro F1',ylim=(0,1),title='All single models: outer mean and sample SD')
    fig.tight_layout();fig.savefig(folder/'single_models_outer_f1.png',dpi=170);plt.close(fig)
    for kind in ['roc','pr']:
        fig,axes=plt.subplots(1,3,figsize=(12,3.8))
        for j,(ax,label) in enumerate(zip(axes,LABELS)):
            for k,m in enumerate(METHODS):
                if len(np.unique(y[:,j]))<2:continue
                if kind=='roc':
                    x,z,_=roc_curve(y[:,j],probabilities[:,k,j]);ax.plot(x,z,label=m)
                else:
                    z,x,_=precision_recall_curve(y[:,j],probabilities[:,k,j]);ax.plot(x,z,label=m)
            ax.set(title=label,xlabel='False positive rate' if kind=='roc' else 'Recall',
                   ylabel='True positive rate' if kind=='roc' else 'Precision',xlim=(0,1),ylim=(0,1))
            ax.legend(fontsize=8)
        fig.suptitle('Pooled outer OOF '+kind.upper());fig.tight_layout()
        fig.savefig(folder/f'outer_oof_{kind}.png',dpi=170);plt.close(fig)


def aggregate_all_folds(folder,data,cfg):
    from .workflow import check_complete
    count=cfg['experiment']['outer_folds'];names=cfg['experiment']['models'];n=len(data.y)
    if not all(check_complete(folder/f'outer_{k:02}') for k in range(1,count+1)):
        raise ValueError('All outer folds must be complete before aggregation.')
    destination=folder/'summary';destination.mkdir(exist_ok=True)
    ids={str(s):i for i,s in enumerate(data.ids)}
    p=np.full((n,3,3),np.nan);base=np.full((n,len(names),3),np.nan)
    seen=np.zeros(n,int);fold_ids=np.zeros(n,int);rows=[];coeff=[];selections=[]
    for fold in range(1,count+1):
        source=folder/f'outer_{fold:02}';saved=load_npz(source/'outer_predictions.npz')
        if saved['model_names'].tolist()!=names or tuple(saved['label_names'])!=LABELS or tuple(saved['method_names'])!=METHODS:
            raise ValueError('Outer prediction model/label/method order mismatch.')
        index=np.asarray([ids[str(s)] for s in saved['sample_ids']])
        if len(set(index))!=len(index) or not np.array_equal(saved['y'],data.y[index]):raise ValueError('Outer prediction ID/label mismatch.')
        expected={r['sample_id'] for r in read_csv(folder/'splits/outer.csv') if int(r['outer_fold'])==fold}
        if set(saved['sample_ids'])!=expected:raise ValueError('Outer predictions are not the frozen validation set.')
        p[index]=saved['probabilities'];base[index]=saved['base_probabilities'];seen[index]+=1;fold_ids[index]=fold
        rows.extend(read_csv(source/'metrics.csv'));coeff.extend(read_csv(source/'meta_coeff.csv'))
        selection=read_json(source/'selection.json');selections.append(selection)
    if not np.all(seen==1) or not np.isfinite(p).all() or not np.isfinite(base).all():raise ValueError('Outer OOF must cover every ID exactly once.')
    write_csv(destination/'fold_metrics.csv',rows)
    means=aggregate_folds(rows);write_csv(destination/'mean_sd.csv',means)
    paired=paired_deltas(rows);write_csv(destination/'paired_deltas.csv',paired)
    paired_summary=[]
    for key in sorted({(r['comparison'],r['scope'],r['metric']) for r in paired}):
        group=[r for r in paired if (r['comparison'],r['scope'],r['metric'])==key]
        v=np.asarray([r['delta'] for r in group if r['delta'] is not None])
        paired_summary.append({'comparison':key[0],'scope':key[1],'metric':key[2],
            'mean_delta':float(v.mean()) if len(v) else None,'sd_delta':float(v.std(ddof=1)) if len(v)>1 else None,
            'positive_folds':int((v>0).sum()),'negative_folds':int((v<0).sum()),'ties':int((v==0).sum()),
            'valid_folds':len(v),'total_folds':count,'better_direction':group[0]['better_direction']})
    write_csv(destination/'paired_summary.csv',paired_summary)
    selection_rows=[]
    for i,s in enumerate(selections,1):
        selection_rows.append({'outer_fold':i,'A':'+'.join(s['A']),'B_and_C':'+'.join(s['S']),
                               'global_best':'+'.join(s['global_best']),'global_best_is_single':s['global_best_is_single']})
    write_csv(destination/'fold_selections.csv',selection_rows)
    scores={(int(r['outer_fold']),r['method']):float(r['value']) for r in rows if r['scope']=='overall' and r['metric']=='f1_macro'}
    comparison=[{**r,'A_macro_f1':scores[(r['outer_fold'],'A_single')],
                 'B_macro_f1':scores[(r['outer_fold'],'B_voting')],
                 'C_macro_f1':scores[(r['outer_fold'],'C_stacking')],
                 'B_minus_A':scores[(r['outer_fold'],'B_voting')]-scores[(r['outer_fold'],'A_single')],
                 'C_minus_B':scores[(r['outer_fold'],'C_stacking')]-scores[(r['outer_fold'],'B_voting')]} for r in selection_rows]
    write_csv(destination/'comparison_by_fold.csv',comparison)
    frequencies=[]
    for role,key in [('A_single','A'),('B_and_C','S'),('global_best','global_best')]:
        values=Counter('+'.join(s[key]) for s in selections)
        frequencies.extend({'role':role,'kind':'subset','candidate':k,'count':v,'fraction':v/count} for k,v in sorted(values.items()))
        for name in names:
            v=sum(name in s[key] for s in selections)
            frequencies.append({'role':role,'kind':'model_inclusion','candidate':name,'count':v,'fraction':v/count})
    write_csv(destination/'selection_frequency.csv',frequencies)
    write_csv(destination/'meta_coefficients_all_folds.csv',coeff)
    save_npz(destination/'outer_oof.npz',sample_ids=data.ids,sequences=data.sequences,y=data.y,
             outer_fold=fold_ids,model_names=np.asarray(names),label_names=np.asarray(LABELS),
             method_names=np.asarray(METHODS),probabilities=p,base_probabilities=base,
             predictions=(p>=cfg['experiment']['threshold']).astype(int))
    pooled=[]
    for name,q in [*[(m,p[:,j]) for j,m in enumerate(METHODS)],*[(f'base_{m}',base[:,j]) for j,m in enumerate(names)]]:
        pooled.extend(metric_rows(evaluate(data.y,q,cfg['experiment']['threshold']),name,'pooled'))
    write_csv(destination/'outer_oof_metrics.csv',pooled)
    write_csv(destination/'prediction_and_error_correlations.csv',diversity(data.y,base,names,cfg['experiment']['threshold']))
    _plots(destination,means,paired,frequencies,data.y,p)
    from openpyxl import Workbook
    wb=Workbook();wb.remove(wb.active)
    for title,values in [('Fold_ABC',comparison),('Mean_SD',means),('Paired_deltas',paired_summary),('Selections',selection_rows),('Pooled_OOF',pooled)]:
        sheet=wb.create_sheet(title);fields=list(values[0]) if values else []
        sheet.append(fields)
        for r in values:sheet.append([r.get(k) for k in fields])
        sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
    wb.save(destination/'summary.xlsx')
    write_json(destination/'interpretation.json',{
        'primary_result':'Outer fold means and sample SD (ddof=1). Pooled outer OOF is separate.',
        'no_outer_reselection':True,'fixed_additional_holdout':False,
        'dependence':'Outer training sets overlap; folds are not independent experiments. No independent-fold significance test performed.',
        'selection':'A=best inner single; B=best inner multi; C=same B subset with fixed LR.',
        'selection_frequencies':'Model counts refer to inner selection, not outer-score winners.',
        'registered_labels':'Zeros include unknown/unrecorded activities.',
        'correlations':'Computed on pooled outer OOF; shared data and fold-specific training limit interpretation.'})
    write_json(folder/'status.json',{'status':'complete','completed_outer_folds':count,'outer_oof_rows':n,
                                    'additional_final_test':False})
