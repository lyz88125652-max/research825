"""Registered-label metrics. Undefined AUC/AP remain NA with explicit reasons."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, jaccard_score
from . import LABELS


LOWER_IS_BETTER = {'hamming_loss', 'brier', 'brier_macro', 'binary_log_loss'}


def validate_probabilities(p, n):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (n, 3) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Need finite (N,3) independent probabilities in [0,1].')
    return p


def evaluate(y, p, threshold=.5):
    y = np.asarray(y)
    if y.shape != (len(y), 3) or len(y) == 0 or not np.isin(y, [0, 1]).all(): raise ValueError('Invalid targets.')
    p = validate_probabilities(p, len(y)); pred = (p >= threshold).astype(int)
    labels, reasons = [], {}
    for j, label in enumerate(LABELS):
        t, z = y[:, j], pred[:, j]
        tp, fn = int(((t == 1)&(z == 1)).sum()), int(((t == 1)&(z == 0)).sum())
        fp, tn = int(((t == 0)&(z == 1)).sum()), int(((t == 0)&(z == 0)).sum())
        both = len(np.unique(t)) == 2
        row = {'label': label, 'n': len(y), 'positives': tp+fn, 'negatives': tn+fp,
               'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
               'precision': tp/(tp+fp) if tp+fp else 0.,
               'recall': tp/(tp+fn) if tp+fn else 0.,
               'specificity': tn/(tn+fp) if tn+fp else None,
               'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
               'accuracy': (tp+tn)/len(y),
               'mcc': (tp*tn-fp*fn)/float(np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))
                      if (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn) else 0.,
               'roc_auc': float(roc_auc_score(t, p[:, j])) if both else None,
               'average_precision': float(average_precision_score(t, p[:, j])) if both else None,
               'brier': float(np.mean((p[:, j]-t)**2))}
        if not both:
            for key in ['roc_auc', 'average_precision']: reasons[f'{label}/{key}'] = 'Only one registered class is present.'
        if tn+fp == 0: reasons[f'{label}/specificity'] = 'No registered zero labels.'
        labels.append(row)
    def mean(key):
        v = [r[key] for r in labels]
        return float(np.mean(v)) if all(x is not None for x in v) else None
    clipped = np.clip(p, 1e-15, 1-1e-15)
    overall = {'f1_macro': mean('f1'), 'precision_macro': mean('precision'),
               'recall_macro': mean('recall'), 'specificity_macro': mean('specificity'),
               'roc_auc_macro': mean('roc_auc'), 'average_precision_macro': mean('average_precision'),
               'f1_micro': float(f1_score(y, pred, average='micro', zero_division=0)),
               'f1_samples': float(f1_score(y, pred, average='samples', zero_division=0)),
               'subset_accuracy': float(np.all(y == pred, axis=1).mean()),
               'hamming_loss': float((y != pred).mean()), 'brier_macro': mean('brier'),
               'binary_log_loss': float(-(y*np.log(clipped)+(1-y)*np.log1p(-clipped)).mean()),
               'jaccard_samples': float(jaccard_score(y, pred, average='samples', zero_division=0)),
               'label_accuracy': float((y == pred).mean())}
    for key, value in overall.items():
        if value is None: reasons['overall/'+key] = 'At least one label-specific component is undefined.'
    return {'overall': overall, 'labels': labels, 'undefined_reasons': reasons}


def metric_rows(result, method, fold):
    records = []
    groups = [('overall', result['overall']), *[(r['label'], r) for r in result['labels']]]
    for scope, row in groups:
        for key, value in row.items():
            if key == 'label': continue
            records.append({'outer_fold': fold, 'method': method, 'scope': scope,
                            'metric': key, 'value': value,
                            'reason': result['undefined_reasons'].get(scope+'/'+key, '')})
    return records


def aggregate_folds(rows):
    groups = {}
    for r in rows: groups.setdefault((r['method'], r['scope'], r['metric']), []).append(r)
    result = []
    for (method, scope, metric), values in sorted(groups.items()):
        v = [float(r['value']) for r in values if r['value'] not in [None, '']]
        result.append({'method': method, 'scope': scope, 'metric': metric,
                       'mean': float(np.mean(v)) if v else None,
                       'sd': float(np.std(v, ddof=1)) if len(v)>1 else None,
                       'minimum': min(v) if v else None, 'maximum': max(v) if v else None,
                       'valid_folds': len(v), 'total_folds': len(values),
                       'undefined_reasons': '; '.join(sorted({r['reason'] for r in values if r['reason']}))})
    return result


def paired_deltas(rows):
    lookup = {(int(r['outer_fold']), r['method'], r['scope'], r['metric']): r['value'] for r in rows}
    output = []
    for fold, method, scope, metric in sorted(lookup):
        if method != 'A_single': continue
        for left, right, comparison in [('B_voting','A_single','B_minus_A'), ('C_stacking','B_voting','C_minus_B')]:
            a, b = lookup[(fold,left,scope,metric)], lookup[(fold,right,scope,metric)]
            v = float(a)-float(b) if a not in [None,''] and b not in [None,''] else None
            output.append({'outer_fold': fold, 'comparison': comparison, 'scope': scope, 'metric': metric,
                           'delta': v, 'better_direction': 'lower' if metric in LOWER_IS_BETTER else 'higher'})
    return output
