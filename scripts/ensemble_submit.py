"""Build the ensemble, tune thresholds on validation and write a submission file.

  python scripts/ensemble_submit.py --models rx50 effb3 effb3b effb3u effb3tx mitb2 --ckpt-dir /kaggle/input --out submission.csv --save-probs ens_probs.pt
  python scripts/ensemble_submit.py --probs ens_probs.pt --out submission_variant.csv      # no model run: reuse saved probabilities
The final submission of the project (leaderboard 0.69911) used rx50, effb3, effb3b, effb3u, effb3tx and mitb2 with plain-tuned thresholds.
"""
import argparse,glob,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import torch
from src.data import DEV,loaders
from src.models import Ens,load_model
from src.engine import predict
from src.decode import tune2,report2,test_probs,submit_from_probs

def main():
    a=argparse.ArgumentParser();a.add_argument('--models',nargs='*',default=[]);a.add_argument('--ckpt-dir',default='.')
    a.add_argument('--out',default='submission.csv');a.add_argument('--save-probs',default=None);a.add_argument('--probs',default=None);a.add_argument('--bs',type=int,default=8)
    g=a.parse_args()
    if g.probs:
        z=torch.load(g.probs);P,Y,C,Pt,Ct=z['P'].to(DEV),z['Y'].to(DEV),z['C'].to(DEV),z['Pt'],z['Ct']
    else:
        ms=[]
        for n in g.models:
            f=glob.glob(os.path.join(g.ckpt_dir,'**',f'unet_{n}.pth'),recursive=True);assert f,f'unet_{n}.pth not found under {g.ckpt_dir}'
            ms.append(load_model(n,f[0],DEV))
        model=Ens(ms).eval();va=loaders(g.bs,2)[1]
        P,Y,_,C=predict(model,va,flip=True);Pt,Ct=test_probs(model)
        if g.save_probs:torch.save({'P':P.cpu(),'Y':Y.cpu(),'C':C.cpu(),'Pt':Pt,'Ct':Ct,'models':g.models},g.save_probs)
    thr,_=tune2(P,Y,C=C);print(thr);print('validation',report2(P,Y,thr,C))
    sub=submit_from_probs(Pt,Ct,thr,g.out);print(sub.assign(ne=sub.mask_rle!=' ').groupby('defect_type').ne.mean().round(3).to_dict())

if __name__=='__main__':main()
