"""GPU batch augmentations (image bilinear, masks nearest where geometry changes) used in the augmentation screen.
POL maps policy names to functions f(x, y) -> (x, y); x: (B,3,H,W) normalized images, y: (B,4,H,W) masks."""
import torch,torch.nn.functional as F
from src.data import H,W

def aff(x,y,s=(.8,1.25),t=(.08,.05),r=3.,p=.7):
    B=x.shape[0];d=x.device;u=lambda a,b:torch.empty(B,device=d).uniform_(a,b)
    on=(torch.rand(B,device=d)<p).float();sc=1+(u(*s)-1)*on;rot=u(-r,r)*3.14159/180*on;tx=u(-t[0],t[0])*on;ty=u(-t[1],t[1])*on
    c,sn=torch.cos(rot),torch.sin(rot)
    th=torch.stack([torch.stack([c/sc,-sn*(H/W)/sc,tx],1),torch.stack([sn*(W/H)/sc,c/sc,ty],1)],1)
    g=F.affine_grid(th,x.shape,align_corners=False)
    return F.grid_sample(x,g,mode='bilinear',padding_mode='reflection',align_corners=False),F.grid_sample(y,g,mode='nearest',padding_mode='reflection',align_corners=False)
def photo(x,y,p=.5):
    B=x.shape[0];d=x.device;r=lambda:torch.rand(B,1,1,1,device=d)
    x=x+r()*1.2*(r()<p).float()*(x-F.avg_pool2d(x,5,1,2,count_include_pad=False))
    b=(r()<p*.6).float();x=b*F.avg_pool2d(x,3,1,1,count_include_pad=False)+(1-b)*x
    x=x+torch.randn_like(x)*r()*.12*(r()<.7).float()
    return x*(1+(r()-.5)*.4)+(r()-.5)*.3,y
def cutout(x,y,n=3,p=.5):
    B,_,Hh,Ww=x.shape;d=x.device
    for _ in range(n):
        h=torch.randint(8,40,(B,),device=d);w=torch.randint(16,100,(B,),device=d);y0=(torch.rand(B,device=d)*(Hh-h)).long();x0=(torch.rand(B,device=d)*(Ww-w)).long()
        ys=torch.arange(Hh,device=d)[None,:,None];xs=torch.arange(Ww,device=d)[None,None,:]
        m=((ys>=y0[:,None,None])&(ys<(y0+h)[:,None,None])&(xs>=x0[:,None,None])&(xs<(x0+w)[:,None,None])&(torch.rand(B,1,1,device=d)<p))[:,None]
        x=torch.where(m,torch.randn_like(x)*.3,x);y=torch.where(m,torch.zeros_like(y),y)
    return x,y
def cutmix(x,y,p=.5):
    B,_,Hh,Ww=x.shape;d=x.device;pm=torch.randperm(B,device=d);w=torch.randint(100,400,(B,),device=d);x0=(torch.rand(B,device=d)*(Ww-w)).long()
    xs=torch.arange(Ww,device=d)[None,None,None,:];m=(xs>=x0[:,None,None,None])&(xs<(x0+w)[:,None,None,None])&(torch.rand(B,1,1,1,device=d)<p)
    return torch.where(m,x[pm],x),torch.where(m,y[pm],y)
def hpmix(x,y,p=.5):
    B=x.shape[0];d=x.device;o=x[torch.randperm(B,device=d)];hp=o-F.avg_pool2d(o,41,1,20,count_include_pad=False)
    return x+(torch.rand(B,1,1,1,device=d)*.7+.3)*(torch.rand(B,1,1,1,device=d)<p).float()*hp,y
def chain(*fs):
    def f(x,y):
        for g_ in fs:x,y=g_(x,y)
        return x,y
    return f
POL={'base':lambda x,y:(x,y),'affine':aff,'photo':photo,'cutout':cutout,'cutmix':cutmix,'hpmix':hpmix,'strong':chain(aff,photo,cutout,hpmix)}

POL["final"]=chain(aff,photo,cutmix,cutout)
