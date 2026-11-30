"""Build labels afresh and align reusable ESM X by exact peptide sequence, never row position."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
from collections import Counter
import numpy as np
from . import LABELS
from .storage import sha256, json_hash, load_npz

RESIDUES = frozenset('ACDEFGHIKLMNPQRSTVWYXBZUO')


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    sequences: np.ndarray
    records: list
    excluded: list
    audit: dict
    hashes: dict
    fingerprint: str


def sequence_error(s):
    if not isinstance(s, str) or not s: return 'empty sequence'
    if set(s) - RESIDUES: return 'unsupported characters or lowercase'
    if len(s) > 1022: return 'length exceeds 1022; no truncation'
    return None


def _source_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    start = 1 if rows and rows[0][0].lower() == 'sequence' else 0
    for i, row in enumerate(rows[start:], start + 1):
        if row and any(row): yield i, row[0]


def read_records(cfg):
    merged, hashes, counts = {}, {}, {}
    path = cfg['data'].get('input_csv')
    if path:
        hashes['input_csv'] = sha256(path)
        with Path(path).open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not {'sequence', *LABELS}.issubset(reader.fieldnames or []): raise ValueError('Input needs sequence and the three label columns.')
            for row in reader:
                s = row['sequence']
                if s in merged: raise ValueError('Merge duplicate sequences before supplying input_csv.')
                if any(row[k] not in ['0', '1'] for k in LABELS): raise ValueError('All labels must be explicit 0/1.')
                merged[s] = dict(row)
    else:
        for j, label in enumerate(LABELS):
            path = cfg['data']['sources'][label]; hashes[label] = sha256(path)
            counts[label] = 0
            for row_number, s in _source_rows(path):
                counts[label] += 1
                if s not in merged: merged[s] = {'sequence': s, **dict.fromkeys(LABELS, '0')}
                merged[s][label] = '1'
                key = 'source_rows_' + label
                merged[s][key] = ','.join(filter(None, [merged[s].get(key, ''), str(row_number)]))
    records, excluded = [], []
    for s in sorted(merged):
        record = merged[s]
        record['sample_id'] = record.get('sample_id') or 'pep_' + hashlib.sha256(s.encode()).hexdigest()[:20]
        record['length'] = len(s)
        record['source_files'] = record.get('source_files') or ';'.join(str(cfg['data']['sources'][label]) for label in LABELS
                                           if record.get('source_rows_'+label)) or str(path or 'input_csv')
        error = sequence_error(s)
        if error: excluded.append({**record, 'reason': error})
        else: records.append(record)
    ids = [r['sample_id'] for r in records]
    if not records or len(set(ids)) != len(ids): raise ValueError('Need nonempty unique sample IDs.')
    audit = {'source_registrations': counts, 'unique_before_exclusion': len(merged),
             'accepted': len(records), 'excluded': len(excluded),
             'positive_counts': {k: sum(int(r[k]) for r in records) for k in LABELS},
             'patterns': dict(Counter(''.join(r[k] for k in LABELS) for r in records)),
             'zero_policy': '0 includes unrecorded/unknown; not necessarily measured negative'}
    return records, excluded, audit, hashes


def load_dataset(cfg):
    records, excluded, audit, hashes = read_records(cfg)
    if cfg['data'].get('cluster_csv'):
        from .storage import read_csv
        rows=read_csv(cfg['data']['cluster_csv'])
        if any(not r.get('sample_id') or not r.get('cluster_id') for r in rows):
            raise ValueError('Cluster CSV requires nonempty sample_id and cluster_id.')
        mapping={r['sample_id']:r['cluster_id'] for r in rows}
        if len(mapping)!=len(rows) or set(mapping)!={r['sample_id'] for r in records}:
            raise ValueError('Cluster IDs must cover accepted sample IDs exactly once.')
        for record in records: record['cluster_id']=mapping[record['sample_id']]
        hashes['cluster_csv']=sha256(cfg['data']['cluster_csv'])
        audit['cluster_validation']={'method':cfg['data']['cluster_method'],'clusters':len(set(mapping.values()))}
    file = Path(cfg['data']['features']); metadata_path = file.with_suffix('.metadata.json')
    from .storage import read_json
    metadata = read_json(metadata_path)
    if (metadata.get('model'), metadata.get('layer'), metadata.get('features'), metadata.get('pooling')) != (
        'facebook/esm2_t33_650M_UR50D', 33, 1280, 'mean over residue tokens; exclude BOS, EOS and padding'):
        raise ValueError('Feature metadata must describe ESM-2 650M layer 33 residue mean.')
    arrays = load_npz(file)
    X, seq = arrays['X'], arrays['sequences']
    if X.shape != (len(seq), 1280) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError('Expected finite float32 ESM features of shape (N,1280).')
    if seq.ndim != 1 or len(set(seq.tolist())) != len(seq): raise ValueError('Duplicate feature sequences.')
    lookup = {str(s): i for i, s in enumerate(seq)}
    if any(r['sequence'] not in lookup for r in records): raise ValueError('Some input peptides lack ESM features; extract them first.')
    take = np.array([lookup[r['sequence']] for r in records])
    y = np.asarray([[int(r[k]) for k in LABELS] for r in records], dtype=np.int64)
    if 'y' in arrays and arrays['y'].shape == (len(seq), 3):
        audit['cached_label_disagreements'] = int((arrays['y'][take] != y).sum())
    audit['features_reused_by_sequence'] = len(records)
    audit['extra_feature_sequences'] = len(seq) - len(records)
    hashes.update(features=sha256(file), feature_metadata=sha256(metadata_path))
    fingerprint = json_hash({'records': records, 'hashes': hashes})
    return Dataset(X[take], y, np.asarray([r['sample_id'] for r in records]),
                   np.asarray([r['sequence'] for r in records]), records, excluded, audit, hashes, fingerprint)
