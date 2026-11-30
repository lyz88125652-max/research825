"""Fit-local epoch selection, fresh full-fit training, and inference-only state."""
import random
from importlib import import_module
import numpy as np
from ..splits import validate_y
from ..metrics import validate_probabilities


class NeuralModel:
    def __init__(self,name,cfg,seed): self.name,self.cfg,self.seed=name,cfg,seed
    def _seed(self):
        import torch
        random.seed(self.seed);np.random.seed(self.seed);torch.manual_seed(self.seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(self.seed)
        t=self.cfg['training']
        torch.use_deterministic_algorithms(t['deterministic'],warn_only=t['deterministic_warn_only'])
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=t['deterministic']
    def _initialize(self,X,y):
        import torch
        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import TensorDataset,DataLoader
        p=self.cfg['model_params'][self.name];validate_y(y);self._seed()
        scaler=StandardScaler(**p['standard_scaler']).fit(X)
        ds=TensorDataset(torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(1),torch.from_numpy(y.astype(np.float32)))
        loader=DataLoader(ds,batch_size=p['batch_size'],shuffle=True,num_workers=0,drop_last=False,
                          generator=torch.Generator().manual_seed(self.seed))
        model=import_module('.'+self.name,__package__).build_network(p['architecture']).to(self.device_)
        if p['loss']!={'name':'BCEWithLogitsLoss','pos_weight':'fit_negative_positive_ratio','reduction':'mean'}:
            raise ValueError('Neural loss must be the prespecified fit-only weighted BCE.')
        weight=torch.tensor((len(y)-y.sum(0))/y.sum(0),dtype=torch.float32,device=self.device_)
        loss=torch.nn.BCEWithLogitsLoss(pos_weight=weight,reduction=p['loss']['reduction'])
        opt=dict(p['optimizer']);opt['betas']=tuple(opt['betas'])
        optimizer=torch.optim.AdamW(model.parameters(),**opt)
        return scaler,loader,model,loss,optimizer
    def _epoch(self,loader,model,loss,optimizer):
        import torch
        model.train();total=0.
        for X,y in loader:
            optimizer.zero_grad(set_to_none=True);v=loss(model(X.to(self.device_)),y.to(self.device_))
            if not torch.isfinite(v): raise ValueError('Non-finite neural training loss.')
            v.backward();optimizer.step();total+=float(v.detach().cpu())*len(y)
        return total/len(loader.dataset)
    def _predict(self,model,scaler,X):
        import torch
        model.eval();out=[];size=self.cfg['model_params'][self.name]['batch_size']
        with torch.inference_mode():
            for start in range(0,len(X),size):
                v=scaler.transform(X[start:start+size]).astype(np.float32)
                out.append(torch.sigmoid(model(torch.from_numpy(v).unsqueeze(1).to(self.device_))).cpu().numpy())
        return validate_probabilities(np.concatenate(out),len(X))
    def fit(self,X,y,sample_ids=None):
        import torch
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
        t=self.cfg['training'];p=self.cfg['model_params'][self.name];requested=t['device']
        if requested=='auto': requested='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        if requested=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA unavailable.')
        if requested=='mps' and not torch.backends.mps.is_available(): raise ValueError('MPS unavailable.')
        self.device_=torch.device(requested)
        fit,valid=next(MultilabelStratifiedShuffleSplit(n_splits=1,test_size=t['neural_validation_fraction'],
                         random_state=self.seed).split(np.zeros(len(y)),y))
        self.internal_split_=(fit,valid)
        scaler,loader,model,criterion,opt=self._initialize(X[fit],y[fit])
        self.history_=[];best=float('inf');best_epoch=1;stale=0
        for epoch in range(1,p['epochs']+1):
            loss=self._epoch(loader,model,criterion,opt)
            q=np.clip(self._predict(model,scaler,X[valid]).astype(float),1e-15,1-1e-15)
            val=float(-(y[valid]*np.log(q)+(1-y[valid])*np.log1p(-q)).mean())
            self.history_.append({'phase':'selection','epoch':epoch,'weighted_train_loss':loss,'validation_log_loss':val})
            if val<best-t['min_delta']: best,best_epoch,stale=val,epoch,0
            else: stale+=1
            if stale>=t['patience']: break
        del model,opt
        self.scaler_,loader,self.estimator_,criterion,opt=self._initialize(X,y)
        for epoch in range(1,best_epoch+1):
            v=self._epoch(loader,self.estimator_,criterion,opt)
            self.history_.append({'phase':'refit','epoch':epoch,'weighted_train_loss':v,'validation_log_loss':None})
        self.estimator_.eval()
        self.details_={'model':self.name,'training_rows':len(y),'seed':self.seed,'device':requested,
            'selected_epochs':best_epoch,'internal_train_rows':len(fit),'internal_validation_rows':len(valid),
            'configured_parameters':p,'fit_positive_weights':((len(y)-y.sum(0))/y.sum(0)).tolist(),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only':t['deterministic_warn_only'],'cudnn_benchmark':False,
            'architecture':str(self.estimator_),'torch_version':torch.__version__,
            'loss':'fit-only weighted BCE; epoch selection by unweighted validation log loss',
            'loader':{'num_workers':0,'shuffle':True,'drop_last':False}}
        return self
    def predict_proba(self,X): return self._predict(self.estimator_,self.scaler_,X)
