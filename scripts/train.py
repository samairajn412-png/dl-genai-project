"""Train one segmentation model and save its weights and thresholds.

Examples (the settings used in the project):
  python scripts/train.py --name effb3b --arch unetpp --enc tu-efficientnet_b3 --epochs 30 --lr 5e-4 --ema 0.999
  python scripts/train.py --name rx50   --arch unet   --enc resnext50_32x4d --epochs 40
  python scripts/train.py --name mitb2  --arch mit    --enc mit_b2 --lr 3e-4 --epochs 30
  python scripts/train.py --name mitb2aug --arch mit --enc mit_b2 --lr 3e-4 --aug final
Outputs: unet_NAME.pth (best epoch), unet_NAME_a..d.pth (best epoch per defect), thr_NAME.json (tuned thresholds).
"""
import argparse,json,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np,torch
from src.data import loaders
from src.models import build,unetpp,mit,Up
from src.engine import fit,predict,tune
from src.augment import POL

class NoRun:
    def log(self,*a,**k):pass
    def finish(self):pass

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--name',required=True);a.add_argument('--arch',default='unetpp',choices=['unetpp','unet','mit'])
    a.add_argument('--enc',default='tu-efficientnet_b3');a.add_argument('--att',default=None);a.add_argument('--up',type=int,default=1)
    a.add_argument('--epochs',type=int,default=30);a.add_argument('--lr',type=float,default=5e-4);a.add_argument('--bs',type=int,default=16)
    a.add_argument('--seed',type=int,default=0);a.add_argument('--ema',type=float,default=.999)
    a.add_argument('--wa',type=float,default=3);a.add_argument('--wb',type=float,default=6)
    a.add_argument('--aug',default='base',choices=list(POL));a.add_argument('--smoke',action='store_true');a.add_argument('--wandb',action='store_true')
    g=a.parse_args()
    torch.manual_seed(g.seed);np.random.seed(g.seed)
    tr,va=loaders(g.bs,4,256 if g.smoke else None,wa=g.wa,wb=g.wb)
    m=mit(g.enc) if g.arch=='mit' else build('unet',g.enc) if g.arch=='unet' else unetpp(g.enc,att=g.att)
    if g.up>1:m=Up(m,g.up)
    if g.wandb:
        import wandb;run=wandb.init(project='25F1001409-t32026',name=g.name,config=vars(g))
    else:run=NoRun()
    ck=f'unet_{g.name}.pth';best=fit(m,tr,va,1 if g.smoke else g.epochs,g.lr,ck,run,ema=g.ema,aug=POL[g.aug])
    m.load_state_dict(torch.load(ck,map_location='cpu'));m.cuda() if torch.cuda.is_available() else None
    P,Y,_,C=predict(m,va,flip=True);thr,sc=tune(P,Y,C=C)
    json.dump(thr,open(f'thr_{g.name}.json','w'));print('best epoch score',best,'| tuned validation score',sc,thr);run.finish()

if __name__=='__main__':main()
