"""Distribution-shift tools: 26 simple image statistics, adversarial validation (can a classifier tell two image sets apart?)
and texture bins (quartiles of the mean absolute horizontal gradient)."""
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

FN=['mean','std','p5','p25','p50','p75','p95','dark','gx','gy']+[f'c{i}' for i in range(8)]+[f'r{i}' for i in range(8)]

def feats_g(g):
    return [g.mean(),g.std(),*np.percentile(g,[5,25,50,75,95]),(g<20).mean(),np.abs(np.diff(g,axis=1)).mean(),np.abs(np.diff(g,axis=0)).mean(),*g.mean(0).reshape(8,-1).mean(1),*g.mean(1).reshape(8,-1).mean(1)]

def image_feats(path):
    return feats_g(np.asarray(Image.open(path).convert('L'),np.float32))

def adversarial_auc(A,B,folds=5):
    X=np.r_[A,B];y=np.r_[np.zeros(len(A)),np.ones(len(B))]
    p=cross_val_predict(HGB(max_iter=200),X,y,cv=folds,method='predict_proba')[:,1]
    return roc_auc_score(y,p)

def texture_bins(g_ref,g_other):
    e=np.quantile(g_ref,[.25,.5,.75]);return np.digitize(g_ref,e),np.digitize(g_other,e)
