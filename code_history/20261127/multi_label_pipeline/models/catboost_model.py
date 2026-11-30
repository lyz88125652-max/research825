def build(t,seed,y):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(loss_function='MultiLogloss',iterations=t['trees'],depth=6,
        learning_rate=.05,random_seed=seed,thread_count=t['jobs'],verbose=False,
        allow_writing_files=False,task_type='CPU')
