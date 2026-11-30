"""One disjoint outer K-fold partition and inner folds confined to each development set."""
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from .config import inner_seed
from .storage import write_csv, read_csv
from . import LABELS


def validate_y(y):
    if y.ndim != 2 or y.shape[1] != 3 or not np.isin(y, [0, 1]).all(): raise ValueError('Expected binary (N,3) targets.')
    if np.any(y.sum(0) == 0) or np.any(y.sum(0) == len(y)): raise ValueError('Every label needs both classes in each partition.')


def check_partition(parts, n):
    seen = np.zeros(n, int)
    for train, valid in parts:
        if len(set(train)) != len(train) or len(set(valid)) != len(valid): raise ValueError('Repeated split indices.')
        if set(train) & set(valid) or set(train) | set(valid) != set(range(n)): raise ValueError('Invalid partition.')
        seen[valid] += 1
    if not np.all(seen == 1): raise ValueError('Every sample must be validation exactly once.')


def make_splits(y, folds, seed, groups=None):
    validate_y(y)
    splitter=MultilabelStratifiedKFold(folds, shuffle=True, random_state=seed)
    if groups is None:
        parts = list(splitter.split(np.zeros(len(y)), y))
    else:
        groups=np.asarray(groups)
        unique=np.unique(groups)
        if len(groups)!=len(y) or len(unique)<folds: raise ValueError('Too few complete sequence clusters for CV.')
        # Supplemental analysis only: stratify the OR labels of entire clusters.
        # Fold sizes need not be exactly 90:10 when cluster sizes differ.
        group_y=np.asarray([y[groups==g].max(0) for g in unique])
        parts=[(np.where(np.isin(groups,unique[a]))[0],np.where(np.isin(groups,unique[b]))[0])
               for a,b in splitter.split(np.zeros(len(unique)),group_y)]
        assert_group_disjoint(parts,groups)
    check_partition(parts, len(y))
    for train, valid in parts: validate_y(y[train]); validate_y(y[valid])
    return parts


def assert_group_disjoint(parts,groups):
    for fit,valid in parts:
        if set(groups[fit])&set(groups[valid]): raise ValueError('Sequence cluster crosses train/validation.')


def dataset_groups(data):
    return np.asarray([r['cluster_id'] for r in data.records]) if 'cluster_id' in data.records[0] else None


def save_splits(folder, data, cfg):
    groups=dataset_groups(data)
    parts = make_splits(data.y, cfg['experiment']['outer_folds'], cfg['experiment']['seed'],groups)
    counts=[]
    def count(indices,outer,inner,partition,seed):
        for j,label in enumerate(LABELS):
            counts.append({'outer_fold':outer,'inner_fold':inner,'partition':partition,'split_seed':seed,
                'samples':len(indices),'label':label,'positive':int(data.y[indices,j].sum()),
                'zero':int(len(indices)-data.y[indices,j].sum()),
                'clusters':None if groups is None else len(set(groups[indices]))})
    write_csv(folder/'splits/outer.csv', [{'sample_id': str(data.ids[i]), 'outer_fold': k}
               for k, (_, valid) in enumerate(parts, 1) for i in valid])
    for k, (dev, test) in enumerate(parts, 1):
        count(dev,k,'','development',cfg['experiment']['seed']);count(test,k,'','outer_validation',cfg['experiment']['seed'])
        inner = make_splits(data.y[dev], cfg['experiment']['inner_folds'], inner_seed(cfg, k),None if groups is None else groups[dev])
        for j,(fit,valid) in enumerate(inner,1):
            count(dev[fit],k,j,'inner_fit',inner_seed(cfg,k));count(dev[valid],k,j,'inner_validation',inner_seed(cfg,k))
        write_csv(folder/f'outer_{k:02}/inner_splits.csv',
                  [{'sample_id': str(data.ids[dev[i]]), 'inner_fold': j}
                   for j, (_, valid) in enumerate(inner, 1) for i in valid])
    write_csv(folder/'splits/split_counts.csv',counts)
    return parts


def read_split(path, ids, y, folds, column):
    rows = read_csv(path)
    if len(rows) != len(ids) or len({r['sample_id'] for r in rows}) != len(ids): raise ValueError('Split IDs repeated or missing.')
    assigned = {r['sample_id']: int(r[column]) for r in rows}
    if set(assigned) != set(ids.tolist()) or set(assigned.values()) != set(range(1, folds+1)):
        raise ValueError('Split IDs/fold numbers do not match the dataset.')
    values = np.asarray([assigned[str(s)] for s in ids])
    parts = [(np.where(values != f)[0], np.where(values == f)[0]) for f in range(1, folds+1)]
    check_partition(parts, len(ids))
    for train, valid in parts: validate_y(y[train]); validate_y(y[valid])
    return parts
