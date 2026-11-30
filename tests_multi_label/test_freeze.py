"""Additional November 30 plan acceptance checks."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from multi_label_pipeline.config import load_config,validate_config,inner_seed,fit_seed
from multi_label_pipeline.storage import read_json,sha256,load_npz,read_csv,write_csv
from multi_label_pipeline.model_io import load_model
from multi_label_pipeline.data import load_dataset
from multi_label_pipeline.oof import build_inner_oof
from multi_label_pipeline.models import check_model_parameters
from multi_label_pipeline.workflow import run
from multi_label_pipeline.splits import make_splits,assert_group_disjoint
from multi_label_pipeline.report import diversity
from test_new_plan import fixture,FakeFactory,ROOT


class FreezeTests(unittest.TestCase):
    def test_separate_prespecified_split_and_fit_seeds(self):
        cfg=load_config(ROOT/'config.yaml',ROOT)
        self.assertEqual(inner_seed(cfg,1),43);self.assertEqual(inner_seed(cfg,10),52)
        self.assertEqual(fit_seed(cfg,1,1),1043);self.assertEqual(fit_seed(cfg,1),1042)
    def test_configuration_rejects_missing_model_or_label_order(self):
        cfg=load_config(ROOT/'config.yaml',ROOT)
        del cfg['model_params']['svm']
        with self.assertRaises(ValueError): validate_config(cfg)
    def test_preflight_rejects_an_implicit_estimator_default(self):
        cfg=load_config(ROOT/'config.yaml',ROOT);del cfg['model_params']['rf']['max_depth']
        with self.assertRaisesRegex(ValueError,'missing'):
            check_model_parameters(cfg)
        cfg=load_config(ROOT/'config.yaml',ROOT);cfg['labels'].reverse()
        with self.assertRaises(ValueError): validate_config(cfg)
    def test_group_disjoint_splits(self):
        y=np.array([[1,0,0],[0,1,0],[0,0,1],[0,1,1]]*20)
        groups=np.repeat(np.arange(40),2)
        parts=make_splits(y,5,42,groups);assert_group_disjoint(parts,groups)
        for dev,test in parts:
            inner=make_splits(y[dev],3,43,groups[dev]);assert_group_disjoint(inner,groups[dev])
    def test_cluster_metadata_is_complete_and_hashed(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            temp=Path(tmp);cfg=fixture(temp);data=load_dataset(cfg)
            path=temp/'clusters.csv'
            write_csv(path,[{'sample_id':str(s),'cluster_id':str(i//2)} for i,s in enumerate(data.ids)])
            cfg['data'].update(cluster_csv=str(path),cluster_method={'algorithm':'synthetic_fixture',
                'identity':.9,'coverage':.8,'coverage_mode':'both','tool_version':'test','command':'synthetic unit test'})
            clustered=load_dataset(cfg)
            self.assertIn('cluster_csv',clustered.hashes);self.assertIn('cluster_id',clustered.records[0])
            self.assertNotEqual(data.fingerprint,clustered.fingerprint)
            run(cfg,ROOT,ROOT/'config.yaml','clusters','prepare')
            write_csv(path,read_csv(path)[:-1])
            with self.assertRaisesRegex(ValueError,'exactly once'): load_dataset(cfg)
    def test_spearman_and_undefined_diversity(self):
        y=np.array([[0,1,0],[1,0,1]]*4)
        p=np.zeros((8,2,3));p[:,0,:]=np.linspace(.1,.8,8)[:,None]
        p[:,1,:]=p[:,0,:]**2
        rows=diversity(y,p,['cnn','rf'],.5)
        self.assertAlmostEqual(rows[0]['probability_spearman'],1.)
        self.assertLess(rows[0]['probability_pearson'],1.)
        p[:]=.2
        self.assertIsNone(diversity(y,p,['cnn','rf'],.5)[0]['probability_spearman'])
    def test_repeated_oof_write_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            temp=Path(tmp);cfg=fixture(temp);data=load_dataset(cfg);dev=np.arange(len(data.y))
            fit,valid=make_splits(data.y,2,43)[0];folder=temp/'duplicate';folder.mkdir()
            with self.assertRaisesRegex(ValueError,'Duplicate OOF write'):
                build_inner_oof(data,dev,[(fit,valid),(fit,valid)],cfg,1,folder,FakeFactory())
    def test_length_only_baseline_uses_exact_prepared_outer_ids(self):
        from multi_label_pipeline.diagnostics import run_diagnostics
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            temp=Path(tmp);cfg=fixture(temp)
            prepared=run(cfg,ROOT,ROOT/'config.yaml','prepared','prepare')
            result=run_diagnostics(prepared,ROOT,ROOT/'configs/diagnostics.yaml',temp/'length',('length',))
            assignments={r['sample_id']:int(r['outer_fold']) for r in read_csv(prepared/'splits/outer.csv')}
            for fold in range(1,11):
                saved=load_npz(result/'length_only'/f'outer_{fold:02}/predictions.npz')
                self.assertEqual(set(saved['sample_ids']),{s for s,f in assignments.items() if f==fold})
                training={r['sample_id'] for r in read_csv(result/'length_only'/f'outer_{fold:02}/model/training_ids.csv')}
                self.assertEqual(training,{s for s,f in assignments.items() if f!=fold})
            self.assertFalse((prepared/'outer_01/metrics.csv').exists())
            run_diagnostics(prepared,ROOT,ROOT/'configs/diagnostics.yaml',temp/'length',('length',))
    def test_interruption_after_freeze_resumes_without_refit_or_meta_updates(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            temp=Path(tmp);cfg=fixture(temp);folder=temp/'runs/resume'
            factory=FakeFactory(folder,temp/'interrupted')
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                run(cfg,ROOT,ROOT/'config.yaml','resume','run',[1],factory)
            outer=folder/'outer_01';self.assertEqual(len(factory.calls),54)
            self.assertEqual(read_json(outer/'status.json')['status'],'failed')
            files=['outer_freeze.json','inner_oof.npz','selection.json','meta/meta_lr.joblib']
            before={p:sha256(outer/p) for p in files}
            audit=outer/'inner/fold_01/cnn/training.json';original=audit.read_bytes()
            audit.write_bytes(original+b'\n')
            with self.assertRaisesRegex(ValueError,'Artifact changed'):
                run(cfg,ROOT,ROOT/'config.yaml','resume','run',[1],factory)
            audit.write_bytes(original)
            run(cfg,ROOT,ROOT/'config.yaml','resume','run',[1],factory)
            self.assertEqual(len(factory.calls),54)
            self.assertEqual(before,{p:sha256(outer/p) for p in files})
            self.assertEqual(read_json(outer/'status.json')['status'],'complete')
            self.assertFalse((folder/'summary').exists())
            # A modified preprocessing file must never be accepted as a checkpoint.
            path=outer/'refit/cnn/preprocessor.joblib';path.write_bytes(path.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'changed'): load_model(outer/'refit/cnn')
            with self.assertRaisesRegex(ValueError,'changed'):
                run(cfg,ROOT,ROOT/'config.yaml','resume','run',[1],factory)


if __name__=='__main__': unittest.main()
