import numpy as np


class LabelwiseXGB:
    def __init__(self,t,seed):self.settings,self.seed=t,seed
    def fit(self,X,y):
        from xgboost import XGBClassifier
        t=self.settings;self.estimators_=[]
        for j in range(3):
            positives=int(y[:,j].sum())
            model=XGBClassifier(objective='binary:logistic',n_estimators=t['trees'],max_depth=6,
                learning_rate=.05,tree_method='hist',eval_metric='logloss',n_jobs=t['jobs'],
                random_state=self.seed,scale_pos_weight=(len(y)-positives)/positives)
            model.fit(X,y[:,j]);self.estimators_.append(model)
        return self
    def predict_proba(self,X):return [m.predict_proba(X) for m in self.estimators_]


def build(t,seed,y):return LabelwiseXGB(t,seed)
