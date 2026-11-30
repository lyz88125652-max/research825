"""Outer 10-fold / inner 5-fold research workflow, redesigned 2026-11-27."""

LABELS = ('antioxidant', 'antimicrobial', 'toxic')
MODEL_ORDER = ('cnn', 'rf', 'lightgbm', 'lr', 'mlp', 'chain', 'catboost', 'xgboost', 'svm')
METHODS = ('A_single', 'B_voting', 'C_stacking')
