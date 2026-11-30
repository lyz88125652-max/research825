def build(cfg,seed,y):
    from sklearn.ensemble import RandomForestClassifier
    from .settings import binary_models
    return binary_models(RandomForestClassifier,cfg,'rf',seed,y)
