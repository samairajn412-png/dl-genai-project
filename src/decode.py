"""Competition-score tools used by the main notebook: two-threshold threshold tuning (tune2), scoring (report2),
per-image Dice and flags (dmat), saving test probabilities and writing submission files from saved probabilities.
Per defect: detection threshold t, mask threshold tm >= t, minimum pixels m, classifier gate g.
"""
import csv,numpy as np,pandas as pd,torch
from src.data import H,W,CL,D,DEV,AC,TestDS,rle_encode
from src.models import tta

TS=(.005,.01,.02,.05,.1,.15,.2,.25,.3,.4,.5,.6)

def tune2(P,Y,ts=TS,ms=(0,50,150,300,600),gs=(0,.2,.4,.6),C=None,wv=None):
    gt=Y.flatten(2).sum(2);ne=gt>0
    w=torch.ones(len(P),device=P.device) if wv is None else wv
    wp=(w[:,None]*ne).sum().item();wn=(w[:,None]*(~ne)).sum().item();res={};tot=0.2
    for c in range(4):
        pm_=P[:,c].flatten(1).max(1).values if C is None else C[:,c]
        y=Y[:,c];g_=gt[:,c];pos=ne[:,c];neg=~pos;S={}
        for t in ts:
            b=P[:,c]>t;S[t]=(b.flatten(1).sum(1),(b&y).flatten(1).sum(1))
        best=(-9,)
        for t in ts:
            pa,ia=S[t]
            for tm in ts:
                if tm<t:continue
                pb,ib=S[tm];u=pb>0
                a=torch.where(u,pb,pa);i=torch.where(u,ib,ia)
                d=2*i/(a+g_).clamp(min=1)
                for m in ms:
                    for g in gs:
                        k=(pa>=max(m,1))&(pm_>g)
                        s=0.7*(w*torch.where(k,d,torch.zeros_like(d)))[pos].sum().item()/wp+0.1*(w*(~k))[neg].sum().item()/wn-0.2*(w*a*k)[neg].sum().item()/(H*W)/wn
                        if s>best[0]:best=(s,t,tm,m,g)
        res[CL[c]]=dict(t=best[1],tm=best[2],m=best[3],g=best[4]);tot+=best[0]
    return res,tot

def report2(P,Y,thr,C=None,wv=None):
    gt=Y.flatten(2).sum(2);ne=gt>0;w=torch.ones(len(P),device=P.device) if wv is None else wv
    D_=torch.zeros(gt.shape,device=gt.device);K=torch.zeros_like(ne);PA=torch.zeros_like(gt)
    for c,k in enumerate(CL):
        t=thr[k];b=P[:,c]>t['t'];pa=b.flatten(1).sum(1)
        bm=P[:,c]>t.get('tm',t['t']);mk=torch.where((bm.flatten(1).sum(1)>0)[:,None,None],bm,b)
        a=mk.flatten(1).sum(1)
        g=P[:,c].flatten(1).max(1).values if C is None else C[:,c]
        keep=(pa>=max(t['m'],1))&(g>t.get('g',0))
        d=2*(mk&Y[:,c]).flatten(1).sum(1)/(a+gt[:,c]).clamp(min=1)
        D_[:,c]=torch.where(keep,d,torch.zeros_like(d));K[:,c]=keep;PA[:,c]=a*keep
    W2=w[:,None].expand_as(D_)
    f=(W2*D_)[ne].sum().item()/W2[ne].sum().item()
    p=1-(W2*PA.float())[~ne].sum().item()/(H*W)/W2[~ne].sum().item()
    e=(W2*(~K).float())[~ne].sum().item()/W2[~ne].sum().item()
    return dict(fg=round(f,4),fp=round(p,4),ea=round(e,4),score=round(0.7*f+0.2*p+0.1*e,4))

def dmat(P,Y,thr,C):
    gt=Y.flatten(2).sum(2);D_=torch.zeros(gt.shape,device=gt.device);K=torch.zeros(gt.shape,dtype=torch.bool,device=gt.device)
    for c,k in enumerate(CL):
        t=thr[k];b=P[:,c]>t['t'];pa=b.flatten(1).sum(1);bm=P[:,c]>t.get('tm',t['t']);mk=torch.where((bm.flatten(1).sum(1)>0)[:,None,None],bm,b)
        d=2*(mk&Y[:,c]).flatten(1).sum(1)/(mk.flatten(1).sum(1)+gt[:,c]).clamp(min=1)
        keep=(pa>=max(t['m'],1))&(C[:,c]>t.get('g',0))
        D_[:,c]=torch.where(keep,d,torch.zeros_like(d));K[:,c]=keep
    return D_.cpu().numpy(),K.cpu().numpy(),(gt>0).cpu().numpy()

@torch.no_grad()
def test_probs(model,bs=16):
    ids=pd.read_csv(D+'sample_submission.csv',keep_default_na=False).image_id.unique().tolist()
    dl=torch.utils.data.DataLoader(TestDS(ids),batch_size=bs,num_workers=2);Ps=[];Cs=[]
    for x in dl:
        with AC():lg,c=tta(model,x.to(DEV),True)
        Ps.append(torch.sigmoid(lg.float()).half().cpu());Cs.append(torch.sigmoid(c.float()).cpu())
    return torch.cat(Ps),torch.cat(Cs)

def submit_from_probs(Pt,Ct,thr,out):
    s=pd.read_csv(D+'sample_submission.csv',keep_default_na=False);ids=s.image_id.unique().tolist();res={}
    for j,i in enumerate(ids):
        for ci,k in enumerate(CL):
            p=Pt[j,ci].float().numpy();t=thr[k];mm=p>t['t'];mk=(p>t.get('tm',t['t'])).astype(np.uint8)
            if mk.sum()==0:mk=mm.astype(np.uint8)
            res[(i,k)]=rle_encode(mk) if mm.sum()>=max(t['m'],1) and Ct[j,ci].item()>t.get('g',0) else ' '
    s['mask_rle']=[res[(i,k)] for i,k in zip(s.image_id,s.defect_type)];s.to_csv(out,index=False,quoting=csv.QUOTE_ALL);return s
