def build(cfg,seed,y):
    from sklearn.svm import SVC
    from .settings import binary_models
    return binary_models(SVC,cfg,'svm',seed,y)
