"""All nonempty voting subsets; meta LR uses only the selected multiple-model subset."""
from itertools import combinations
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from . import MODEL_ORDER, LABELS
from .metrics import validate_probabilities
from .storage import json_hash


SELECTION_RULE = 'inner pooled Macro-F1 desc; Macro AP desc; fewer models; fixed model ID order; unrounded'


def validate_tensor(p, y, names):
    p = np.asarray(p)
    if len(set(names)) != len(names) or p.shape != (len(y),len(names),3): raise ValueError('Probability tensor shape/order mismatch.')
    for j in range(len(names)): validate_probabilities(p[:,j],len(y))
    return p


def average(p, names, subset):
    if not subset or len(set(subset)) != len(subset) or not set(subset).issubset(names): raise ValueError('Invalid subset.')
    return np.mean(p[:, [names.index(n) for n in subset]], axis=1)


def rank_subsets(p, y, names, threshold=.5):
    p = validate_tensor(p, y, names); rows=[]
    for size in range(1,len(names)+1):
        for subset in combinations(names,size):
            q = average(p,names,subset); z = q >= threshold
            tp = ((y == 1)&z).sum(0); fp = ((y == 0)&z).sum(0); fn = ((y == 1)&~z).sum(0)
            den = 2*tp+fp+fn
            f1 = np.divide(2*tp,den,out=np.zeros(3,dtype=float),where=den!=0).mean()
            both = all(len(np.unique(y[:,j]))==2 for j in range(3))
            ap = float(np.mean([average_precision_score(y[:,j],q[:,j]) for j in range(3)])) if both else None
            auc = float(np.mean([roc_auc_score(y[:,j],q[:,j]) for j in range(3)])) if both else None
            rows.append({'candidate': '+'.join(subset),'model_count': size,
                         'f1_macro': float(f1),'average_precision_macro':ap,'roc_auc_macro':auc})
    rows.sort(key=lambda r: (-r['f1_macro'], -(r['average_precision_macro'] if r['average_precision_macro'] is not None else -1),
                            r['model_count'], tuple(MODEL_ORDER.index(n) for n in r['candidate'].split('+'))))
    return [{'rank': i, **r} for i,r in enumerate(rows,1)]


def select_candidates(ranking):
    single = next(r for r in ranking if r['model_count']==1)
    multiple = next(r for r in ranking if r['model_count']>=2)
    return single['candidate'].split('+'), multiple['candidate'].split('+')


class LabelwiseStacker:
    def __init__(self, settings, seed): self.settings, self.seed = dict(settings), seed
    def fit(self,p,y,names):
        from .models.settings import complete
        p=validate_tensor(p,y,names);self.names_=list(names);self.estimators_=[];self.warnings_=[];self.convergence_=[]
        for j in range(3):
            if len(np.unique(y[:,j]))!=2: raise ValueError('Meta LR needs both classes.')
            params={**self.settings,'random_state':self.seed};complete(LogisticRegression,params)
            model=LogisticRegression(**params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');model.fit(p[:,:,j],y[:,j])
            self.warnings_.extend(str(w.message) for w in caught);self.estimators_.append(model)
            self.convergence_.append({'label':LABELS[j],'n_iter':model.n_iter_.tolist(),
                'max_iter':self.settings['max_iter'],
                'converged':not any(w.category.__name__=='ConvergenceWarning' for w in caught),
                'warnings':[str(w.message) for w in caught]})
        return self
    def coefficients(self):
        return [{'label': label,'model_order': self.names_, 'coef':m.coef_[0].tolist(),
                 'intercept':float(m.intercept_[0]),'classes':m.classes_.tolist()}
                for label,m in zip(LABELS,self.estimators_)]
    def fingerprint(self): return json_hash(self.coefficients())
    def predict_proba(self,p,names):
        if list(names)!=self.names_: raise ValueError('Meta model column order mismatch.')
        p=validate_tensor(p,np.zeros((len(p),3),int),names);before=self.fingerprint()
        result=np.column_stack([m.predict_proba(p[:,:,j])[:,list(m.classes_).index(1)] for j,m in enumerate(self.estimators_)])
        if self.fingerprint()!=before: raise ValueError('Meta coefficients changed during prediction.')
        return validate_probabilities(result,len(p))
