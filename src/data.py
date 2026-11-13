"""Data layer: constants, run-length encoding, image preparation, datasets and loaders.
The training-time augmentation of the baseline recipe lives in DS.__getitem__.
"""
import os,json,numpy as np,pandas as pd,torch
from PIL import Image
from sklearn.model_selection import train_test_split
D=os.environ.get('DATA_DIR','/kaggle/input/competitions/industrial-surface-defect-detection/public/')
H,W=128,800
CL=['defect_a','defect_b','defect_c','defect_d']
MEAN=np.array([0.485,0.456,0.406],np.float32)
STD=np.array([0.229,0.224,0.225],np.float32)
DEV='cuda' if torch.cuda.is_available() else 'cpu'
AC=lambda:torch.autocast(DEV,enabled=DEV=='cuda')

def rle_decode(r):
    m=np.zeros(H*W,np.uint8)
    if isinstance(r,str) and r.strip():
        x=list(map(int,r.split()))
        for a,b in zip(x[0::2],x[1::2]):m[a-1:a-1+b]=1
    return m.reshape(W,H).T

def rle_encode(m):
    p=np.concatenate([[0],m.T.flatten(),[0]])
    r=np.where(p[1:]!=p[:-1])[0]+1
    r[1::2]-=r[::2]
    return ' '.join(map(str,r)) if len(r) else ' '

def prep(im):
    return torch.from_numpy(np.ascontiguousarray(((np.asarray(im,np.float32)/255-MEAN)/STD).transpose(2,0,1)))

def load_train():
    t=pd.read_csv(D+'train.csv')
    return t.pivot(index='image_id',columns='defect_type',values='mask_rle')[CL]

def split(w,seed=42):
    k=w.notna().astype(int).astype(str).apply(''.join,axis=1)
    k=k.where(k.map(k.value_counts())>=5,'rare')
    return train_test_split(w.index.tolist(),test_size=0.1,random_state=seed,stratify=k.values)

class DS(torch.utils.data.Dataset):
    def __init__(self,w,ids,aug=False):
        self.ids=list(ids);self.r=w.loc[self.ids].values;self.aug=aug
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        im=np.array(Image.open(D+'train/'+self.ids[i]+'.jpg').convert('RGB'))
        m=np.stack([rle_decode(r) for r in self.r[i]],-1)
        if self.aug:
            if torch.rand(1)<.5:im,m=im[:,::-1],m[:,::-1]
            if torch.rand(1)<.5:im,m=im[::-1],m[::-1]
            im=np.clip(im*(1+0.4*(torch.rand(1).item()-.5))+40*(torch.rand(1).item()-.5),0,255)
            if torch.rand(1)<.5:im=np.clip(im+torch.randn(im.shape).numpy()*4,0,255)
        return prep(im),torch.from_numpy(np.ascontiguousarray(m.transpose(2,0,1))).float()

class TestDS(torch.utils.data.Dataset):
    def __init__(self,ids):self.ids=list(ids)
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):return prep(np.array(Image.open(D+'test/'+self.ids[i]+'.jpg').convert('RGB')))

def loaders(bs=16,nw=4,n=None,seed=42,bal=True,wa=4,wb=10):
    w=load_train();a,b=split(w,seed)
    if n:a,b=a[:n],b[:max(n//4,bs)]
    dl=lambda ids,aug,**k:torch.utils.data.DataLoader(DS(w,ids,aug),batch_size=bs,num_workers=nw,pin_memory=True,**k)
    if bal:
        x=w.loc[a].notna();sw=(1+wa*x['defect_a']+wb*x['defect_b']).astype(float).values
        tr=dl(a,True,sampler=torch.utils.data.WeightedRandomSampler(sw,len(a),replacement=True),drop_last=True)
    else:tr=dl(a,True,shuffle=True,drop_last=True)
    return tr,dl(b,False)
