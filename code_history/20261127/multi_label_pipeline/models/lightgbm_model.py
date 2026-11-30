def build(t,seed,y):
    from lightgbm import LGBMClassifier
    from sklearn.multioutput import MultiOutputClassifier
    return MultiOutputClassifier(LGBMClassifier(objective='binary',n_estimators=t['trees'],
        learning_rate=.05,num_leaves=31,class_weight='balanced',random_state=seed,n_jobs=t['jobs'],verbosity=-1),n_jobs=1)
