"""One disjoint outer K-fold partition and inner folds confined to each development set."""
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from .config import inner_seed
from .storage import write_csv, read_csv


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


def make_splits(y, folds, seed):
    validate_y(y)
    parts = list(MultilabelStratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    check_partition(parts, len(y))
    for train, valid in parts: validate_y(y[train]); validate_y(y[valid])
    return parts


def save_splits(folder, data, cfg):
    parts = make_splits(data.y, cfg['experiment']['outer_folds'], cfg['experiment']['seed'])
    write_csv(folder/'splits/outer.csv', [{'sample_id': str(data.ids[i]), 'outer_fold': k}
               for k, (_, valid) in enumerate(parts, 1) for i in valid])
    for k, (dev, test) in enumerate(parts, 1):
        inner = make_splits(data.y[dev], cfg['experiment']['inner_folds'], inner_seed(cfg, k))
        write_csv(folder/f'outer_{k:02}/inner_splits.csv',
                  [{'sample_id': str(data.ids[dev[i]]), 'inner_fold': j}
                   for j, (_, valid) in enumerate(inner, 1) for i in valid])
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
