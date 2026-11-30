def build(t,seed,y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import ClassifierChain
    return ClassifierChain(LogisticRegression(C=t['linear_c'],max_iter=2000,
        class_weight='balanced',solver='lbfgs',random_state=seed),
        order=t['chain_order'],cv=t['chain_folds'],random_state=seed)
