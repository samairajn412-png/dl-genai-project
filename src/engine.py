"""Prediction, validation metrics, coarse threshold tuning and the training loop (AdamW + OneCycle, AMP, optional EMA,
classification-head loss, best-epoch and best-per-defect checkpoints). `aug` is an optional GPU batch augmentation (see augment.py).
"""
import torch,torch.nn.functional as F
from src.data import H,W,CL,DEV,AC
from src.models import fwd,tta
from src.losses import loss_fn

@torch.no_grad()
def predict(model,dl,flip=False):
    model.eval();P=[];Y=[];C=[];L=0;n=0
    for b in dl:
        pair=isinstance(b,(list,tuple));x=(b[0] if pair else b).to(DEV)
        with AC():lg,c=tta(model,x,flip)
        P.append(torch.sigmoid(lg.float()).half())
        if c is not None:C.append(torch.sigmoid(c.float()))
        if pair:
            y=b[1].to(DEV);Y.append(y.bool());L+=loss_fn(lg.float(),y).item()*len(x);n+=len(x)
    return torch.cat(P),(torch.cat(Y) if Y else None),(L/n if n else None),(torch.cat(C) if C else None)

def fgdice(P,Y,t=.5,m=200):
    pb=P>t;pa=pb.flatten(2).sum(2);gt=Y.flatten(2).sum(2)
    d=2*(pb&Y).flatten(2).sum(2)/(pa+gt).clamp(min=1)
    k=pa>=max(m,1);ne=gt>0
    return torch.where(k,d,torch.zeros_like(d))[ne].mean().item(),(k==ne).float().mean().item()

def perclass(P,Y,t=.3):
    pb=P>t;gt=Y.flatten(2).sum(2);pa=pb.flatten(2).sum(2)
    d=2*(pb&Y).flatten(2).sum(2)/(pa+gt).clamp(min=1);ne=gt>0
    return {k[-1]:round(d[:,i][ne[:,i]].mean().item(),3) for i,k in enumerate(CL)}

def tune(P,Y,ts=(.02,.05,.1,.15,.2,.25,.3,.4,.5,.6),ms=(0,50,150,300,600),gs=(0,.2,.4,.6),C=None):
    gt=Y.flatten(2).sum(2);ne=gt>0;npos=ne.sum().item();nneg=(~ne).sum().item();res={};tot=0.2
    for c in range(4):
        best=(-9,.5,0,0);pm=P[:,c].flatten(1).max(1).values if C is None else C[:,c]
        for t in ts:
            pb=P[:,c]>t;pa=pb.flatten(1).sum(1)
            d=2*(pb&Y[:,c]).flatten(1).sum(1)/(pa+gt[:,c]).clamp(min=1)
            for m in ms:
                for g in gs:
                    k=(pa>=max(m,1))&(pm>g)
                    s=0.7*torch.where(k,d,torch.zeros_like(d))[ne[:,c]].sum().item()/npos+0.1*(~k)[~ne[:,c]].sum().item()/nneg-0.2*(pa*k)[~ne[:,c]].sum().item()/(H*W)/nneg
                    if s>best[0]:best=(s,t,m,g)
        res[CL[c]]=dict(t=best[1],m=best[2],g=best[3]);tot+=best[0]
    return res,tot

def report(P,Y,thr,C=None):
    gt=Y.flatten(2).sum(2);ne=gt>0
    D_=torch.zeros(gt.shape,device=gt.device);K=torch.zeros_like(ne);PA=torch.zeros_like(gt)
    for c,k in enumerate(CL):
        t=thr[k];pb=P[:,c]>t['t'];pa=pb.flatten(1).sum(1)
        g=P[:,c].flatten(1).max(1).values if C is None else C[:,c]
        keep=(pa>=max(t['m'],1))&(g>t.get('g',0))
        d=2*(pb&Y[:,c]).flatten(1).sum(1)/(pa+gt[:,c]).clamp(min=1)
        D_[:,c]=torch.where(keep,d,torch.zeros_like(d));K[:,c]=keep;PA[:,c]=pa*keep
    f=D_[ne].mean().item();p=1-(PA[~ne].float()/(H*W)).mean().item();e=(~K)[~ne].float().mean().item()
    return dict(fg=round(f,4),fp=round(p,4),ea=round(e,4),score=round(0.7*f+0.2*p+0.1*e,4))

def fit(model,tr,va,epochs,lr,ckpt,run,ema=0.,aug=None):
    model.to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=epochs*len(tr),pct_start=.15)
    sc=torch.amp.GradScaler('cuda',enabled=DEV=='cuda');best=-1;bc={k:-1 for k in 'abcd'}
    em=torch.optim.swa_utils.AveragedModel(model,multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema),use_buffers=True) if ema else None
    for e in range(epochs):
        model.train();tl=0
        for x,y in tr:
            x,y=x.to(DEV,non_blocking=True),y.to(DEV,non_blocking=True)
            if aug is not None:x,y=aug(x,y)
            with AC():lg,c=fwd(model,x)
            l=loss_fn(lg.float(),y)
            if c is not None:l=l+0.4*F.binary_cross_entropy_with_logits(c.float(),y.flatten(2).amax(2))
            opt.zero_grad(set_to_none=True);sc.scale(l).backward();sc.step(opt);sc.update();sch.step();tl+=l.item()
            if em is not None:em.update_parameters(model)
        ev=em.module if em is not None else model
        P,Y,vl,C=predict(ev,va);d,a=fgdice(P,Y,.3,0);s=tune(P,Y,(.2,.4),(0,100),(0,),C)[1];pc=perclass(P,Y)
        run.log(dict(epoch=e,train_loss=tl/len(tr),val_loss=vl,val_dice=d,val_empty_acc=a,val_score=s,**{'dice_'+k:v for k,v in pc.items()}))
        print(f'ep{e} train {tl/len(tr):.4f} val {vl:.4f} dice {d:.3f} empty_acc {a:.3f} score {s:.4f} per-class dice {pc}')
        if s>best:best=s;torch.save(ev.state_dict(),ckpt)
        for k in 'abcd':
            if pc[k]>bc[k]:bc[k]=pc[k];torch.save(ev.state_dict(),ckpt.replace('.pth',f'_{k}.pth'))
        del P,Y,C
    return best
