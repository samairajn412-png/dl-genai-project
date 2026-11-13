"""Training loss: weighted BCE + class-level soft Dice + per-image Dice (empty images weighted by NEGW)."""
import torch
import torch.nn.functional as F

PW=torch.tensor([3.,6.,1.,1.]).view(1,4,1,1)
NEGW=0.3

def dice_loss(lg,y):
    p=torch.sigmoid(lg);i=(p*y).sum((0,2,3))
    return (1-(2*i+1)/(p.sum((0,2,3))+y.sum((0,2,3))+1)).mean()

def pair_dice_loss(lg,y):
    p=torch.sigmoid(lg);i=(p*y).sum((2,3));d=1-(2*i+1)/(p.sum((2,3))+y.sum((2,3))+1)
    pos=(y.sum((2,3))>0).float()
    return (d*pos).sum()/pos.sum().clamp(min=1)+NEGW*(d*(1-pos)).mean()

def loss_fn(lg,y):return F.binary_cross_entropy_with_logits(lg,y,pos_weight=PW.to(lg.device))+dice_loss(lg,y)+pair_dice_loss(lg,y)


