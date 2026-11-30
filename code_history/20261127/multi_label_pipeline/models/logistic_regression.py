def build(t,seed,y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import MultiOutputClassifier
    return MultiOutputClassifier(LogisticRegression(C=t['linear_c'],max_iter=2000,
        class_weight='balanced',solver='lbfgs',random_state=seed),n_jobs=1)
