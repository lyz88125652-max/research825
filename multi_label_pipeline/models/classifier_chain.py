def build(cfg,seed,y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import ClassifierChain
    from .settings import complete,resolve
    p=resolve(cfg['model_params']['chain'],cfg,seed,y)
    if set(p)!={'order','cv','random_state','chain_method','verbose','base_estimator'}:
        raise ValueError('Classifier Chain settings must be explicit and complete.')
    base=p.pop('base_estimator');complete(LogisticRegression,base)
    # True outer labels never enter this chain. Its internal CV is fit-local.
    return ClassifierChain(estimator=LogisticRegression(**base),**p)
