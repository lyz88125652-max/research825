def build(cfg,seed,y):
    from lightgbm import LGBMClassifier
    from .settings import binary_models
    return binary_models(LGBMClassifier,cfg,'lightgbm',seed,y,extra=('verbosity',))
