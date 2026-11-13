"""CPU-only distribution-shift analysis: can simple image statistics tell test images from training images, and how are
test images spread over the texture bins (quartiles of the training/validation gradient)?
  python scripts/shift_analysis.py        (DATA_DIR environment variable points to the competition data)
"""
import os,sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from src.data import D,load_train,split
from src.shift import FN,image_feats,adversarial_auc,texture_bins

def main():
    tr_all=load_train();tr_ids=tr_all.index.tolist();va_ids=set(split(tr_all)[1]);te_ids=pd.read_csv(D+'sample_submission.csv').image_id.unique().tolist()
    rs=np.random.default_rng(0).permutation(len(tr_ids));tr_s=[tr_ids[i] for i in rs if tr_ids[i] not in va_ids][:3000]
    FT=np.array([image_feats(D+'train/'+i+'.jpg') for i in tr_s]);FE=np.array([image_feats(D+'test/'+i+'.jpg') for i in te_ids])
    FV=np.array([image_feats(D+'train/'+i+'.jpg') for i in sorted(va_ids)])
    print('train vs test AUC',round(adversarial_auc(FT,FE),3))
    y=np.r_[np.zeros(len(FT)),np.ones(len(FE))];X=np.r_[FT,FE]
    print(pd.Series({k:round(roc_auc_score(y,X[:,i]),3) for i,k in enumerate(FN)}).sort_values().tail(8))
    bv,be=texture_bins(FV[:,8],FE[:,8])
    print('share per texture bin  validation',(np.bincount(bv,minlength=4)/len(bv)).round(3),' test',(np.bincount(be,minlength=4)/len(be)).round(3))

if __name__=='__main__':main()
