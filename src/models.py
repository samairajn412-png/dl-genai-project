"""Model builders: pretrained U-Net / Unet++ with a classification head, taller-input wrappers (Up, Up2),
MiT transformer U-Net, scratch networks, flip test-time augmentation and the probability-averaging ensemble.
REGISTRY maps the model names used in the notebooks to their builders (weights file: unet_NAME.pth).
"""
import torch,torch.nn as nn,torch.nn.functional as F

def pretrained(enc='resnet34',w='imagenet'):
    import segmentation_models_pytorch as smp
    return smp.Unet(enc,encoder_weights=w,in_channels=3,classes=4)

def unetpp(enc='resnet34',w='imagenet',att=None):
    import segmentation_models_pytorch as smp
    return smp.UnetPlusPlus(enc,encoder_weights=w,in_channels=3,classes=4,decoder_attention_type=att,aux_params=dict(classes=4,dropout=0.2))

def build(arch='unetpp',enc='resnet34',w='imagenet',cls=True):
    import segmentation_models_pytorch as smp
    return getattr(smp,{'unet':'Unet','unetpp':'UnetPlusPlus','fpn':'FPN'}[arch])(enc,encoder_weights=w,in_channels=3,classes=4,aux_params=dict(classes=4,dropout=0.2) if cls else None)

def fwd(model,x):
    o=model(x)
    return o if isinstance(o,tuple) else (o,None)

class Up(nn.Module):
    def __init__(self,m,s=2):super().__init__();self.m=m;self.s=s
    def forward(self,x):
        x=F.interpolate(x,scale_factor=(self.s,1),mode='bilinear',align_corners=False)
        lg,c=fwd(self.m,x)
        return F.avg_pool2d(lg,(self.s,1)),c

class Up2(nn.Module):
    def __init__(self,m,sh=2,sw=2):super().__init__();self.m=m;self.sh=sh;self.sw=sw
    def forward(self,x):
        x=F.interpolate(x,scale_factor=(self.sh,self.sw),mode='bilinear',align_corners=False)
        lg,c=fwd(self.m,x)
        return F.avg_pool2d(lg,(self.sh,self.sw)),c

def mit(enc='mit_b2',w='imagenet'):
    import segmentation_models_pytorch as smp
    return smp.Unet(enc,encoder_weights=w,classes=4,aux_params=dict(classes=4,dropout=0.2))

def tta(model,x,flip):
    lg,c=fwd(model,x)
    if not flip:return lg,c
    L=[lg];Cs=[] if c is None else [c]
    for d in ((3,),(2,),(2,3)):
        l2,c2=fwd(model,x.flip(d));L.append(l2.flip(d))
        if c is not None:Cs.append(c2)
    return sum(L)/4,(sum(Cs)/4 if Cs else None)

class Ens(nn.Module):
    def __init__(self,ms,w=None):
        super().__init__();w=w or [1]*len(ms)
        self.ms=nn.ModuleList([m for m,x in zip(ms,w) if x>0]);self.w=[x for x in w if x>0]
    def forward(self,x):
        o=[fwd(m,x) for m in self.ms]
        p=sum(w*torch.sigmoid(a.float()) for w,(a,_) in zip(self.w,o))/sum(self.w)
        c=[(w,b) for w,(_,b) in zip(self.w,o) if b is not None]
        cp=sum(w*torch.sigmoid(b.float()) for w,b in c)/sum(w for w,_ in c) if c else None
        lg=lambda q:torch.logit(q.clamp(1e-6,1-1e-6))
        return lg(p),(None if cp is None else lg(cp))

def dc(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))

class RB(nn.Module):
    def __init__(self,i,o):
        super().__init__()
        self.c=nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o))
        self.s=nn.Identity() if i==o else nn.Sequential(nn.Conv2d(i,o,1,bias=False),nn.BatchNorm2d(o))
    def forward(self,x):return F.relu(self.c(x)+self.s(x))

class ResUNet(nn.Module):
    def __init__(self,c=(32,64,128,256,384,512),n=4):
        super().__init__()
        self.enc=nn.ModuleList([RB(3 if i==0 else c[i-1],c[i]) for i in range(len(c))])
        self.up=nn.ModuleList([nn.ConvTranspose2d(c[i],c[i-1],2,2) for i in range(len(c)-1,0,-1)])
        self.dec=nn.ModuleList([RB(c[i-1]*2,c[i-1]) for i in range(len(c)-1,0,-1)])
        self.pool=nn.MaxPool2d(2);self.out=nn.Conv2d(c[0],n,1)
        self.cls=nn.Sequential(nn.Dropout(0.2),nn.Linear(c[-1]*2,n))
        for m in self.modules():
            if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d)):nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
        nn.init.constant_(self.out.bias,-3.)
    def forward(self,x):
        s=[]
        for i,e in enumerate(self.enc):
            x=e(x if i==0 else self.pool(x));s.append(x)
        c=self.cls(torch.cat([x.mean((2,3)),x.amax((2,3))],1))
        for u,d,k in zip(self.up,self.dec,s[-2::-1]):
            x=d(torch.cat([u(x),k],1))
        return self.out(x),c

class UNetScratch(nn.Module):
    def __init__(self,c=(32,64,128,256,512),n=4):
        super().__init__()
        self.enc=nn.ModuleList([dc(3 if i==0 else c[i-1],c[i]) for i in range(len(c))])
        self.up=nn.ModuleList([nn.ConvTranspose2d(c[i],c[i-1],2,2) for i in range(len(c)-1,0,-1)])
        self.dec=nn.ModuleList([dc(c[i-1]*2,c[i-1]) for i in range(len(c)-1,0,-1)])
        self.pool=nn.MaxPool2d(2);self.out=nn.Conv2d(c[0],n,1)
    def forward(self,x):
        s=[]
        for i,e in enumerate(self.enc):
            x=e(x if i==0 else self.pool(x));s.append(x)
        for u,d,k in zip(self.up,self.dec,s[-2::-1]):
            x=d(torch.cat([u(x),k],1))
        return self.out(x)

REGISTRY={
    'rx50':lambda:build('unet','resnext50_32x4d',None),
    'effb3':lambda:unetpp('tu-efficientnet_b3',None),
    'effb3b':lambda:unetpp('tu-efficientnet_b3',None),
    'effb3u':lambda:Up(unetpp('tu-efficientnet_b3',None,'scse'),2),
    'effb3tx':lambda:Up(unetpp('tu-efficientnet_b3',None,'scse'),2),
    'effb3f':lambda:Up2(unetpp('tu-efficientnet_b3',None,'scse'),2,2),
    'mitb2':lambda:mit('mit_b2',None),
    'mitb2aug':lambda:mit('mit_b2',None),
    'mitb3aug':lambda:mit('mit_b3',None),
}
for _n in ('cutmix','photo','cutout','affine','strong'):REGISTRY['pol_'+_n]=REGISTRY['mitb2']

def load_model(name,path,device='cpu'):
    m=REGISTRY[name]();m.load_state_dict(torch.load(path,map_location=device));return m.to(device).eval()

