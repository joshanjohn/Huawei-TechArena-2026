import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

def trainGradientBoostedCommittee(trainFeatures, trainLabels, testFeatures, numSeeds=3):
    params = {
        "objective": "binary",
        "learning_rate": 0.04,
        "num_leaves": 45,
        "max_depth": 7,
        "min_child_samples": 80,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
    }
    
    committeePredictions = []
    
    for seedIdx in range(numSeeds):
        currentSeed = 42 + seedIdx * 17
        trainDataset = lgb.Dataset(trainFeatures, label=trainLabels)
        currentParams = dict(params, random_state=currentSeed)
        
        booster = lgb.train(
            currentParams,
            trainDataset,
            num_boost_round=350,
        )
        
        preds = booster.predict(testFeatures)
        committeePredictions.append(preds)
        
    averagedPredictions = np.mean(committeePredictions, axis=0)
    return averagedPredictions
