"""Plan acceptance checks. Synthetic scores are never research results."""
import copy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
import yaml

from multi_label_pipeline import MODEL_ORDER,LABELS,METHODS
from multi_label_pipeline.config import load_config
from multi_label_pipeline.data import load_dataset
from multi_label_pipeline.splits import make_splits,read_split
from multi_label_pipeline.ensemble import rank_subsets,select_candidates,average,LabelwiseStacker
from multi_label_pipeline.metrics import evaluate,aggregate_folds,paired_deltas
from multi_label_pipeline.storage import write_csv,write_json,read_json,read_csv,save_npz,load_npz,sha256
from multi_label_pipeline.workflow import run

ROOT=Path(__file__).resolve().parents[1]


def fixture(folder):
    cfg=load_config(ROOT/'config.yaml',ROOT)
    # 125 synthetic peptides, including rare multilabel combinations.
    y=np.array([[1,0,0]]*30+[[0,1,0]]*30+[[0,0,1]]*30+[[0,1,1]]*30+[[1,1,0]]*3+[[1,1,1]]*2)
    letters='ACDEFGHIKLMNPQRSTVWY'
    sequences=np.array(['AC'+letters[i//20]+letters[i%20] for i in range(len(y))])
    rng=np.random.default_rng(6);X=rng.normal(size=(len(y),1280)).astype(np.float32)
    X[:,0]=np.arange(len(y));X[:,1:4]=y
    source=folder/'labels.csv';features=folder/'features.npz'
    write_csv(source,[{'sequence':s,**dict(zip(LABELS,map(int,z)))} for s,z in zip(sequences,y)])
    # Reverse cached order: loader must join by sequence, not row index.
    save_npz(features,X=X[::-1],y=np.zeros_like(y),sequences=sequences[::-1])
    write_json(features.with_suffix('.metadata.json'),{'model':'facebook/esm2_t33_650M_UR50D','layer':33,'features':1280,
                'pooling':'mean over residue tokens; exclude BOS, EOS and padding'})
    cfg['data'].update(input_csv=str(source),features=str(features))
    cfg['output_dir']=str(folder/'runs')
    return cfg


class FakeModel:
    def __init__(self,name,seed,log,run_folder=None,fail_marker=None):
        self.name,self.seed,self.log=name,seed,log
        self.run_folder,self.fail_marker=run_folder,fail_marker
    def fit(self,X,y,sample_ids=None):
        self.details_={'synthetic':True,'seed':self.seed,'training_rows':len(y)}
        self.ids=set(sample_ids);self.fit_rows=set(X[:,0].astype(int))
        self.log.append((self.name,self.ids,self.fit_rows));del self.log
        return self
    def predict_proba(self,X):
        # Fit-only reload probes are allowed. Real outer prediction must wait
        # until every refit and the immutable outer freeze record are saved.
        if self.seed%1000==42 and not set(X[:,0].astype(int)).issubset(self.fit_rows):
            if set(X[:,0].astype(int))&self.fit_rows: raise AssertionError('Evaluation entered fit.')
            if self.run_folder:
                fold=(self.seed-42)//1000
                outer=Path(self.run_folder)/f'outer_{fold:02}'
                if not (outer/'outer_freeze.json').exists(): raise AssertionError('Outer prediction before freeze.')
                for name in MODEL_ORDER:
                    if not (outer/'refit'/name/'bundle.json').exists(): raise AssertionError('Outer prediction before every model was saved.')
            if self.fail_marker and not Path(self.fail_marker).exists():
                Path(self.fail_marker).touch();raise RuntimeError('Synthetic outer prediction interruption')
        j=MODEL_ORDER.index(self.name)
        return np.clip(.12+.7*X[:,1:4]+.12*np.sin(X[:,:1]+j),.01,.99)


class FakeFactory:
    def __init__(self,run_folder=None,fail_marker=None):
        self.calls=[];self.run_folder=run_folder;self.fail_marker=fail_marker
    def __call__(self,name,cfg,seed):
        return FakeModel(name,seed,self.calls,self.run_folder,self.fail_marker)


class UnitTests(unittest.TestCase):
    def test_all_511_subsets_and_fixed_id_tie_break(self):
        y=np.array([[0,0,0],[1,1,1]]*6)
        p=np.repeat((.1+.8*y)[:,None,:],9,axis=1)
        rows=rank_subsets(p,y,list(MODEL_ORDER))
        self.assertEqual(len(rows),511);self.assertEqual(len({r['candidate'] for r in rows}),511)
        self.assertEqual(sum(r['model_count']==1 for r in rows),9)
        self.assertEqual(sum(r['model_count']>=2 for r in rows),502)
        a,b=select_candidates(rows);self.assertEqual(a,['cnn']);self.assertEqual(b,['cnn','rf'])
        self.assertEqual(rows[0]['model_count'],1)
    def test_average_before_threshold(self):
        p=np.array([[[.9,.9,.9],[.49,.49,.49],[.49,.49,.49]]])
        q=average(p,['cnn','rf','lightgbm'],['cnn','rf','lightgbm'])
        self.assertTrue(np.all(q>=.5));self.assertTrue(np.all((p>=.5).mean(1)<.5))
    def test_probability_and_order_validation(self):
        y=np.array([[0,0,0],[1,1,1]]*4);p=np.repeat((.1+.8*y)[:,None],2,axis=1)
        for value in [np.nan,-.1,1.1]:
            q=p.copy();q[0,0,0]=value
            with self.assertRaises(ValueError):rank_subsets(q,y,['cnn','rf'])
        model=LabelwiseStacker(load_config(ROOT/'config.yaml',ROOT)['meta_lr'],42).fit(p,y,['cnn','rf'])
        before=model.fingerprint();model.predict_proba(p,['cnn','rf']);self.assertEqual(before,model.fingerprint())
        self.assertEqual(len(model.estimators_),3)
        with self.assertRaises(ValueError):model.predict_proba(p,['rf','cnn'])
    def test_metrics_na_and_fold_vs_pooled(self):
        r=evaluate(np.zeros((4,3),int),np.full((4,3),.2))
        self.assertIsNone(r['overall']['roc_auc_macro']);self.assertEqual(r['overall']['f1_macro'],0.)
        self.assertTrue(r['undefined_reasons'])
        rows=[{'method':'A','scope':'overall','metric':'f1_macro','value':v,'reason':''} for v in [0.,1.,None]]
        summary=aggregate_folds(rows)[0]
        self.assertEqual(summary['mean'],.5);self.assertEqual(summary['valid_folds'],2)
        self.assertAlmostEqual(summary['sd'],np.sqrt(.5))
    def test_dataset_uses_csv_labels_and_sequence_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=fixture(Path(tmp));d=load_dataset(cfg)
            np.testing.assert_array_equal(d.X[:,1:4],d.y)
            self.assertGreater(d.audit['cached_label_disagreements'],0)
            self.assertEqual(len(set(d.ids)),len(d.y))
    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=fixture(Path(tmp));p=Path(cfg['data']['input_csv']);rows=read_csv(p)
            for row in rows:row['sample_id']='same'
            write_csv(p,rows)
            with self.assertRaises(ValueError):load_dataset(cfg)


class IntegrationTests(unittest.TestCase):
    def test_ten_by_five_pipeline_resume_leakage_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(tmp);cfg=fixture(folder);factory=FakeFactory(folder/'runs/synthetic')
            result=run(cfg,ROOT,ROOT/'config.yaml','synthetic','run',[1],factory)
            self.assertEqual(len(factory.calls),9*6)
            self.assertFalse((result/'summary').exists())
            with self.assertRaisesRegex(ValueError,'every outer fold'):
                run(cfg,ROOT,ROOT/'config.yaml','synthetic','report',None,factory)
            run(cfg,ROOT,ROOT/'config.yaml','synthetic','run',None,factory)
            self.assertEqual(len(factory.calls),540)
            d=load_dataset(cfg);outer=read_split(result/'splits/outer.csv',d.ids,d.y,10,'outer_fold')
            seen=[]
            for k,(dev,test) in enumerate(outer,1):
                sub=result/f'outer_{k:02}';test_ids=set(d.ids[test]);seen.extend(d.ids[test].tolist())
                inner=read_split(sub/'inner_splits.csv',d.ids[dev],d.y[dev],5,'inner_fold')
                for record in sub.rglob('training_ids.csv'):
                    self.assertFalse(test_ids&{r['sample_id'] for r in read_csv(record)})
                for j,(fit,valid) in enumerate(inner,1):
                    for name in MODEL_ORDER:
                        fitted={r['sample_id'] for r in read_csv(sub/f'inner/fold_{j:02}/{name}/training_ids.csv')}
                        self.assertEqual(fitted,set(d.ids[dev[fit]]));self.assertFalse(fitted&set(d.ids[dev[valid]]))
                selection=read_json(sub/'selection.json');self.assertEqual(selection['B'],selection['C'])
                self.assertGreaterEqual(len(selection['S']),2)
                self.assertTrue(read_json(sub/'meta_invariance.json')['unchanged'])
                self.assertTrue(all(r['unchanged'] for r in read_json(sub/'base_invariance.json')))
                self.assertTrue(np.all(load_npz(sub/'inner_oof.npz')['write_counts']==1))
                self.assertEqual(read_json(sub/'outer_freeze.json')['model_names'],list(MODEL_ORDER))
                for name in MODEL_ORDER:
                    self.assertTrue(read_json(sub/'refit'/name/'reload_check.json')['passed'])
                    self.assertEqual({r['sample_id'] for r in read_csv(sub/'refit'/name/'training_ids.csv')},set(d.ids[dev]))
                saved=load_npz(sub/'outer_predictions.npz');self.assertEqual(saved['probabilities'].shape,(len(test),3,3))
                names=saved['model_names'].tolist()
                np.testing.assert_allclose(saved['probabilities'][:,1],average(saved['base_probabilities'],names,selection['S']))
                np.testing.assert_array_equal(saved['predictions'],(saved['probabilities']>=.5).astype(int))
            self.assertEqual(len(seen),len(set(seen)));self.assertEqual(set(seen),set(d.ids))
            pooled=load_npz(result/'summary/outer_oof.npz');self.assertEqual(pooled['probabilities'].shape,(len(d.y),3,3))
            self.assertEqual(len(read_csv(result/'summary/fold_selections.csv')),10)
            self.assertTrue((result/'summary/summary.xlsx').is_file())
            self.assertTrue((result/'summary/meta_coefficients.png').is_file())
            self.assertEqual(len(read_csv(result/'summary/prediction_and_error_correlations_by_fold.csv')),10*3*36)
            from multi_label_pipeline.diagnostics import run_diagnostics
            auxiliary=run_diagnostics(result,ROOT,ROOT/'configs/diagnostics.yaml',folder/'auxiliary')
            self.assertEqual(read_json(auxiliary/'status.json')['status'],'complete')
            self.assertTrue((auxiliary/'source_groups/mean_sd.csv').is_file())
            run(cfg,ROOT,ROOT/'config.yaml','synthetic','run',None,factory)
            self.assertEqual(len(factory.calls),540)
            changed=copy.deepcopy(cfg);changed['meta_lr']['C']=2.
            with self.assertRaisesRegex(ValueError,'changed'):run(changed,ROOT,ROOT/'config.yaml','synthetic','run',None,factory)
            path=result/'splits/outer.csv';old=path.read_bytes();path.write_bytes(old+b'\n')
            with self.assertRaisesRegex(ValueError,'Artifact changed'):run(cfg,ROOT,ROOT/'config.yaml','synthetic','run',None,factory)
            path.write_bytes(old)
            source=Path(cfg['data']['input_csv']);text=source.read_text();source.write_text(text+'\n')
            with self.assertRaisesRegex(ValueError,'changed'):run(cfg,ROOT,ROOT/'config.yaml','synthetic','run',None,factory)


if __name__=='__main__':unittest.main()
