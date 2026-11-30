"""Real estimator API smoke checks, using only small synthetic data."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from multi_label_pipeline import MODEL_ORDER
from multi_label_pipeline.config import load_config
from multi_label_pipeline.models import make_model
from multi_label_pipeline.splits import make_splits
from multi_label_pipeline.model_io import save_model,load_model,state_fingerprint
from multi_label_pipeline.storage import write_json

ROOT=Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def test_all_nine_model_interfaces(self):
        cfg=load_config(ROOT/'config.yaml',ROOT)
        cfg['training'].update(jobs=1,patience=1,device='cpu')
        for name in ['rf','lightgbm','xgboost']: cfg['model_params'][name]['n_estimators']=3
        cfg['model_params']['catboost']['iterations']=3
        for name in ['cnn','mlp']: cfg['model_params'][name].update(epochs=2,batch_size=32)
        y=np.array([[1,0,0],[0,1,0],[0,0,1],[0,1,1],[1,1,0],[1,1,1]]*15)
        rng=np.random.default_rng(3);X=rng.normal(size=(len(y),1280)).astype(np.float32)
        X[:,:3]+=y*2
        fit,valid=make_splits(y,3,42)[0]
        ids=np.array([f'synthetic_{i}' for i in range(len(y))])
        for name in MODEL_ORDER:
            with self.subTest(model=name):
                model=make_model(name,cfg,42).fit(X[fit],y[fit],ids[fit])
                p=model.predict_proba(X[valid])
                self.assertEqual(p.shape,(len(valid),3));self.assertTrue(np.isfinite(p).all())
                self.assertTrue(((0<=p)&(p<=1)).all())
                self.assertEqual(model.details_['training_rows'],len(fit))
                with tempfile.TemporaryDirectory() as temp:
                    destination=Path(temp)
                    write_json(destination/'training.json',model.details_)
                    saved=save_model(model,destination,X[fit],cfg)
                    before=state_fingerprint(saved)
                    np.testing.assert_allclose(p,saved.predict_proba(X[valid]),atol=1e-6,rtol=1e-5)
                    self.assertEqual(before,state_fingerprint(saved))
                if getattr(model,'scaler_',None) is not None:
                    np.testing.assert_allclose(model.scaler_.mean_,X[fit].mean(0,dtype=np.float64))
                if hasattr(model,'internal_split_'):
                    a,b=model.internal_split_
                    self.assertFalse(set(a)&set(b));self.assertEqual(set(a)|set(b),set(range(len(fit))))


if __name__=='__main__':unittest.main()
