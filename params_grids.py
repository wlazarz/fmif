test_params = {
    'IF': {
        'n_estimators': [100, 200, 500],
        'max_samples': [0.3, 0.5, 0.7],
        'contamination': [0.05],
        'max_features': [0.3, 0.5, 0.7],
        'random_state': [42]
    },
    'LOF': {
        'n_neighbors': [10, 20, 35, 50],
        'contamination': [0.05],
        'metric': ['hamming', 'jaccard', 'euclidean'],
        'leaf_size': [30, 50, 100]
    },
    'CBLOF': {
        'n_clusters': [5, 10, 15],
        'alpha': [0.6, 0.8, 0.9],
        'beta': [3, 5, 10],
        'contamination': [0.05],
        'use_weights': [True, False],
        'check_estimator': [False],
        'random_state': [42]
    },
    'EDM-CIF': {
        'n_estimators': [200, 300, 500],
        'max_samples': ['auto', 0.1, 0.2, 0.5, 0.7, 1.0],
        'max_features': [0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
        'contamination': [0.05],
        'random_state': [144],
        'partitioning_split': [False],
        'n_candidates': [10],
        'dhlim': [True],
        'multi_split': [True],
        'm': [2, 3, 5, 7, 10]
    },
    'DIF': {
        'hidden_dim': [[128, 64], [128, 64, 32]],
        'rep_dim': [10, 20, 32],
        'activation': ['relu','tanh', 'sigmoid'],
        'dropout': [0.1, 0.3],
        'skip_connection': ['concat'],
        'n_ensemble': [10, 20],
        'n_estimators': [5, 10],
        'max_samples': [0.5, 0.3, 0.7],
        'batch_size': [64, 512],
        'device': ['cuda'],
        'random_state': [42]
    },
    'EIF': {
        'ntrees': [100, 200, 500],
        'sample_size': [0.3, 0.5, 0.7, 0.9],
        'limit': [None, 4, 8, 16, 32],
        'ExtensionLevel': [0, 0.2, 0.5, 0.7, 0.9]
    },
    'OPT-IF': {
        'num_trees': [100, 200],
        'lsh_family': ['L2SH', 'ALSH', 'L1SH'],
        'granularity': [0.5, 0.7, 1.0],
        'threshold': [100, 200],
    }
}

def adjust_extension_level(len_df):
    perc = [0.3, 0.6, 1.0]
    result = [round(i*len_df) for i in perc]
    return result
