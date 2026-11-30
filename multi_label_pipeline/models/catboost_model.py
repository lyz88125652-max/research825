def build(cfg,seed,y):
    from catboost import CatBoostClassifier
    from .settings import binary_models
    return binary_models(CatBoostClassifier,cfg,'catboost',seed,y)
