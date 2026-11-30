"""Atomic artifacts, content fingerprints and immutable resume checks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_json(path): return json.loads(Path(path).read_text())


def write_bytes(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(value);tmp.replace(path)


def save_figure(figure,path,**kwargs):
    path=Path(path);tmp=path.with_name(path.stem+'.tmp'+path.suffix)
    figure.savefig(tmp,**kwargs);tmp.replace(path)


def write_csv(path, rows, fields=None):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f: return {k: f[k] for k in f.files}


def code_hash(root):
    files = [root / 'run_nested.py', root / 'requirements_multi_label.txt',
             *sorted((root / 'multi_label_pipeline').rglob('*.py'))]
    if (root/'run_diagnostics.py').exists(): files.append(root/'run_diagnostics.py')
    return json_hash({str(p.relative_to(root)): sha256(p) for p in files})


class RunLock:
    """Prevent two writers from starting the same run simultaneously."""
    def __init__(self, folder): self.path = Path(folder) / '.run.lock'
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.path.open('x') as f: f.write(str(os.getpid()))
        except FileExistsError:
            raise ValueError(f'Run is locked: {self.path}. Check that no process is running before removing a stale lock.')
        return self
    def __exit__(self, *args): self.path.unlink(missing_ok=True)


def artifact_hashes(folder, exclude=()):
    return {str(p.relative_to(folder)): sha256(p) for p in sorted(Path(folder).rglob('*'))
            if p.is_file() and str(p.relative_to(folder)) not in exclude
            and not p.name.endswith('.tmp')}
