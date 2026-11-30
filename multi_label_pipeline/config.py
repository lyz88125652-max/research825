"""Versioned protocol, explicit settings and separate split/fit seeds."""
import copy
import math
from pathlib import Path
import yaml
from . import MODEL_ORDER, LABELS


def load_config(path, root):
    root, path = Path(root), Path(path)
    cfg = yaml.safe_load(path.read_text())
    if isinstance(cfg.get('model_params'), str):
        cfg['model_params'] = yaml.safe_load((path.parent / cfg['model_params']).read_text())
    validate_config(cfg)
    cfg = copy.deepcopy(cfg)
    for key in ['input_csv', 'features', 'cluster_csv']:
        if cfg['data'].get(key):
            cfg['data'][key] = str((root / cfg['data'][key]).resolve())
    cfg['data']['sources'] = {k: str((root / v).resolve()) for k, v in cfg['data']['sources'].items()}
    cfg['output_dir'] = str((root / cfg['output_dir']).resolve())
    return cfg


def validate_config(cfg):
    expected = {'schema_version','labels','experiment','selection','model_params','data',
                'output_dir','meta_lr','training','artifacts'}
    if set(cfg) != expected or cfg['schema_version'] != 2:
        raise ValueError('Use the complete 2026-11-30 schema (version 2).')
    if cfg['labels'] != list(LABELS): raise ValueError('Label order must be antioxidant, antimicrobial, toxic.')
    e, t, m, a = cfg['experiment'], cfg['training'], cfg['meta_lr'], cfg['artifacts']
    names = e['models']
    if len(names) < 2 or len(set(names)) != len(names) or any(n not in MODEL_ORDER for n in names):
        raise ValueError('Use at least two distinct known model IDs.')
    if names != [n for n in MODEL_ORDER if n in names]: raise ValueError('Model order must follow MODEL_ORDER.')
    if set(cfg['model_params']) != set(MODEL_ORDER) or any(not isinstance(v, dict) or not v for v in cfg['model_params'].values()):
        raise ValueError('Specify parameters for all nine models before running.')
    if cfg['selection'] != {'primary':'f1_macro','tie_break':['average_precision_macro','size','model_ids'],'refit':'all_models'}:
        raise ValueError('Selection/refit rules differ from the prespecified protocol.')
    for key in ['outer_folds','inner_folds']:
        if type(e[key]) is not int or e[key] < 2: raise ValueError('Need at least two folds.')
    if type(e['seed']) is not int or e['seed'] < 0 or type(e['inner_seed_stride']) is not int or e['inner_seed_stride'] < 1:
        raise ValueError('Invalid seed specification.')
    if e['threshold'] != .5: raise ValueError('The protocol fixes threshold=0.5.')
    if m['solver'] != 'lbfgs' or m['penalty'] != 'l2' or m['class_weight'] is not None or not m['fit_intercept']:
        raise ValueError('Meta LR requires L2, lbfgs, intercept and class_weight=None.')
    if not math.isfinite(m['C']) or m['C'] <= 0 or m['max_iter'] < 1: raise ValueError('Invalid meta LR settings.')
    if t['jobs'] == 0 or t['device'] not in ['auto','cpu','cuda','mps']: raise ValueError('Invalid jobs/device.')
    if not 0 < t['neural_validation_fraction'] < .5 or t['patience'] < 1 or t['min_delta'] < 0:
        raise ValueError('Invalid neural epoch selection settings.')
    for key in ['deterministic','deterministic_warn_only']:
        if type(t[key]) is not bool: raise ValueError('Determinism settings must be explicit booleans.')
    for name in ['cnn','mlp']:
        p = cfg['model_params'][name]
        if set(p) != {'epochs','batch_size','architecture','optimizer','loss','validation_log_loss','standard_scaler'}:
            raise ValueError('Incomplete neural model settings: '+name)
        if p['epochs'] < 1 or p['batch_size'] < 1: raise ValueError('Invalid neural epochs/batch size.')
    if a['probe_size'] < 1 or a['prediction_atol'] < 0 or a['prediction_rtol'] < 0:
        raise ValueError('Invalid serialization check settings.')
    if bool(cfg['data'].get('cluster_csv')) != bool(cfg['data'].get('cluster_method')):
        raise ValueError('Cluster validation requires both cluster_csv and a prespecified cluster_method description.')
    if cfg['data'].get('cluster_csv'):
        protocol=cfg['data']['cluster_method']
        keys={'algorithm','identity','coverage','coverage_mode','tool_version','command'}
        if not isinstance(protocol,dict) or set(protocol)!=keys or any(protocol[k] in [None,''] for k in keys):
            raise ValueError('Prespecify algorithm, identity, coverage, coverage_mode, tool_version and command for clusters.')
        if not 0<protocol['identity']<=1 or not 0<protocol['coverage']<=1:
            raise ValueError('Cluster identity/coverage must be in (0,1].')


def inner_seed(cfg, fold):
    return cfg['experiment']['seed'] + cfg['experiment']['inner_seed_stride'] * fold


def fit_seed(cfg, outer_fold, inner_fold=None):
    # Model RNG is independent of the seed used to assign the five inner folds.
    return cfg['experiment']['seed'] + 1000 * outer_fold + (inner_fold or 0)
