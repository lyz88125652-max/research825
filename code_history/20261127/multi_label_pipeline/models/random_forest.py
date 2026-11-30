def build(t,seed,y):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.multioutput import MultiOutputClassifier
    return MultiOutputClassifier(RandomForestClassifier(n_estimators=t['trees'],
        class_weight='balanced_subsample',random_state=seed,n_jobs=t['jobs']),n_jobs=1)
