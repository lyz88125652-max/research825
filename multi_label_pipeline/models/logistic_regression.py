def build(cfg,seed,y):
    from sklearn.linear_model import LogisticRegression
    from .settings import binary_models
    return binary_models(LogisticRegression,cfg,'lr',seed,y)
