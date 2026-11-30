"""Strict experiment configuration. Seeds and tie-breaking are fixed in advance."""
import copy
from pathlib import Path
import math
import yaml
from . import MODEL_ORDER


def load_config(path, root):
    with Path(path).open() as f: cfg = yaml.safe_load(f)
    validate_config(cfg)
    cfg = copy.deepcopy(cfg)
    for key in ['input_csv', 'features']:
        if cfg['data'].get(key): cfg['data'][key] = str((root / cfg['data'][key]).resolve())
    cfg['data']['sources'] = {k: str((root / v).resolve()) for k, v in cfg['data']['sources'].items()}
    cfg['output_dir'] = str((root / cfg['output_dir']).resolve())
    return cfg


def validate_config(cfg):
    if set(cfg) != {'experiment', 'data', 'output_dir', 'meta_lr', 'training'}:
        raise ValueError('Unexpected or missing top-level configuration keys.')
    e, t, m = cfg['experiment'], cfg['training'], cfg['meta_lr']
    names = e['models']
    if len(names) < 2 or len(set(names)) != len(names) or any(n not in MODEL_ORDER for n in names):
        raise ValueError('Use at least two distinct known model IDs.')
    if names != [n for n in MODEL_ORDER if n in names]: raise ValueError('Model order must follow the fixed MODEL_ORDER.')
    for key in ['outer_folds', 'inner_folds']:
        if type(e[key]) is not int or e[key] < 2: raise ValueError('Need at least two folds.')
    if type(e['seed']) is not int or e['seed'] < 0 or type(e['inner_seed_stride']) is not int or e['inner_seed_stride'] < 1:
        raise ValueError('Invalid seed specification.')
    if e['threshold'] != 0.5: raise ValueError('This plan fixes threshold=0.5; create a separate protocol to change it.')
    if m['solver'] != 'lbfgs' or m['class_weight'] is not None: raise ValueError('Meta LR requires lbfgs and class_weight=None.')
    for v in [m['C'], t['linear_c'], t['svm_c'], t['learning_rate']]:
        if not math.isfinite(v) or v <= 0: raise ValueError('C and learning rate must be finite and positive.')
    for key in ['trees', 'neural_epochs', 'neural_batch_size', 'patience', 'chain_folds']:
        if type(t[key]) is not int or t[key] < (2 if key == 'chain_folds' else 1): raise ValueError(f'Invalid {key}.')
    if type(m['max_iter']) is not int or m['max_iter'] < 1: raise ValueError('Invalid meta max_iter.')
    if t['jobs'] == 0 or t['device'] not in ['auto', 'cpu', 'cuda', 'mps']: raise ValueError('Invalid jobs/device.')
    if not 0 < t['neural_validation_fraction'] < .5 or sorted(t['chain_order']) != [0, 1, 2]:
        raise ValueError('Invalid neural validation fraction or chain order.')


def inner_seed(cfg, fold):
    return cfg['experiment']['seed'] + cfg['experiment']['inner_seed_stride'] * fold
