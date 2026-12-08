import os as _release_os
from env import *
from functools import lru_cache
import math
import cv2,numpy as np,torch
from torch import nn
import torch.nn.functional as F

def warp(image,flow):
    """Sample source image at target pixel + target-to-source displacement."""
    squeeze=image.ndim==3
    if squeeze:image=image[None]
    if flow.ndim==3:flow=flow[None]
    n,c,h,w=image.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=image.device,dtype=image.dtype),torch.arange(w,device=image.device,dtype=image.dtype),indexing='ij')
    x=xx[None]+flow[:,0];y=yy[None]+flow[:,1]
    inside=(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
    grid=torch.stack((2*x/max(w-1,1)-1,2*y/max(h-1,1)-1),-1)
    result=F.grid_sample(image,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
    return (result[0],inside[0,None]) if squeeze else (result,inside[:,None])
def upscale_flow(flow,h,w):return F.interpolate(flow[None],size=(h,w),mode='bilinear',align_corners=False)[0]*4.
def oracle_alpha(b,g,y,eps=1e-10):
    d=g-b;denom=(d*d).sum(-3,keepdim=True);numerator=(d*(y-b)).sum(-3,keepdim=True)
    return torch.where(denom>eps,(numerator/denom.clamp_min(eps)).clamp(0,1),torch.zeros_like(denom))
def blend(b,g,alpha):return b+alpha*(g-b)
def uint8(image):return np.rint(np.clip(image,0,1)*255).astype(np.uint8)

_registration_grids={}
@torch.no_grad()
def register_g(image):
    h,w=image.shape[-2:];key=(h,w,str(image.device))
    if key not in _registration_grids:
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=image.device,dtype=image.dtype),torch.linspace(-1,1,w,device=image.device,dtype=image.dtype),indexing='ij')
        shift=image.new_tensor([2*REGISTRATION['source_dx_HR']/(w-1),2*REGISTRATION['source_dy_HR']/(h-1)])
        _registration_grids[key]=torch.stack((xx,yy),-1)[None]+shift
    result=F.grid_sample(image[None],_registration_grids[key],mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)
    return torch.round(result*255)/255

class FeatureBuilder:
    def __init__(self,clip,device='cuda'):
        self.clip=clip;self.device=torch.device(device)
        self.b=np.load(branch_file(clip,'B'),mmap_mode='r');self.g=np.load(branch_file(clip,'G'),mmap_mode='r')
        with np.load(flow_file(clip)) as f:self.fwd=f['forward'];self.back=f['backward']
        self.lr=[]
        for path in clip['lr']:
            a=cv2.imread(str(DATA/path));assert a is not None;self.lr.append(a[:,:,::-1].copy())
        self.h,self.w=self.b.shape[1:3];self.n=len(self.b);self._images={}
    def image(self,branch,index):
        k=(branch,index)
        if k not in self._images:
            arr=self.b[index] if branch=='B' else self.g[index]
            self._images[k]=torch.from_numpy(np.array(arr).transpose(2,0,1).copy()).to(self.device).float()/255
            if branch=='G':self._images[k]=register_g(self._images[k])
        return self._images[k]
    def clear_old(self,index):
        self._images={k:v for k,v in self._images.items() if abs(k[1]-index)<=2}
    def lr_tensor(self,i):return torch.from_numpy(self.lr[i].transpose(2,0,1).copy()).to(self.device).float()/255
    def aligned(self,t,s):
        if s<0 or s>=self.n:
            return torch.zeros(3,self.h,self.w,device=self.device),torch.zeros(3,self.h,self.w,device=self.device),torch.zeros(1,self.h,self.w,device=self.device),torch.zeros(2,self.h,self.w,device=self.device)
        if s==t-1:flow=self.back[t-1];reverse=self.fwd[t-1]
        elif s==t+1:flow=self.fwd[t];reverse=self.back[t]
        else:raise ValueError('Only adjacent frames')
        flow=torch.from_numpy(flow).to(self.device);reverse=torch.from_numpy(reverse).to(self.device)
        reversed_warped,inside=warp(reverse,flow);fb=(flow+reversed_warped).square().sum(0).sqrt()
        threshold=.5+.01*(flow.square().sum(0).sqrt()+reversed_warped.square().sum(0).sqrt())
        warped_lr,_=warp(self.lr_tensor(s),flow);photo=(self.lr_tensor(t)-warped_lr).abs().mean(0)
        valid=inside & (fb[None]<threshold[None]) & (photo[None]<.1)
        hrflow=upscale_flow(flow,self.h,self.w)
        bw,hrinside=warp(self.image('B',s),hrflow);gw,_=warp(self.image('G',s),hrflow)
        mask=F.interpolate(valid.float()[None],size=(self.h,self.w),mode='nearest')[0]*hrinside.float()
        return bw*mask,gw*mask,mask,hrflow
    @torch.no_grad()
    def features(self,t):
        self.clear_old(t);b=self.image('B',t);g=self.image('G',t)
        prevb,prevg,mp,fp=self.aligned(t,t-1);nextb,nextg,mn,_=self.aligned(t,t+1)
        def dog(a):
            hwc=a.permute(1,2,0).cpu().numpy()
            v=cv2.GaussianBlur(hwc,(0,0),1.)-cv2.GaussianBlur(hwc,(0,0),2.)
            return torch.from_numpy(v.transpose(2,0,1).copy()).to(self.device)
        base=torch.cat((b,g,g-b,prevb,prevg,nextb,nextg,mp,mn),0)
        return torch.cat((base,dog(b),dog(g)),0),fp,mp
    def gt(self,t):
        where=self.clip['gt_indices'].index(t);a=cv2.imread(str(DATA/self.clip['gt'][where]));assert a is not None
        return torch.from_numpy(a[:,:,::-1].transpose(2,0,1).copy()).to(self.device).float()/255

class Block(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.body=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.SiLU(),nn.Conv2d(cout,cout,3,padding=1),nn.SiLU())
    def forward(self,x):return self.body(x)
class FusionNet(nn.Module):
    def __init__(self,mode='aligned_dog',width=24):
        super().__init__();self.mode=mode;cin={'single':9,'aligned':23,'aligned_dog':29}[mode]
        self.enc1=Block(cin,width);self.enc2=Block(width,width*2);self.mid=Block(width*2,width*3)
        self.dec2=Block(width*5,width*2);self.dec1=Block(width*3,width);self.head=nn.Conv2d(width,1,1)
        nn.init.normal_(self.head.weight,std=.01);nn.init.constant_(self.head.bias,math.log(.010099/(1-.010099)))
    def forward(self,x):
        if self.mode=='single':x=x[:,:9]
        elif self.mode=='aligned':x=x[:,:23]
        # Deterministic channel conditioning; RGB information is retained.
        z=x.clone();z[:,:6]=2*x[:,:6]-1;z[:,6:9]=4*x[:,6:9]
        if self.mode!='single':z[:,9:21]=2*x[:,9:21]-1
        if self.mode=='aligned_dog':z[:,23:29]=8*x[:,23:29]
        x=z
        a=self.enc1(x);b=self.enc2(F.avg_pool2d(a,2));c=self.mid(F.avg_pool2d(b,2))
        d=self.dec2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b),1))
        d=self.dec1(torch.cat((F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a),1))
        # Full [0,1] interval, including exact zero fallback; no 35% cap.
        return ((torch.sigmoid(self.head(d))-.0001)/.9999).clamp(0,1)
def reconstruction(pred,gt):return (pred-gt).square().mean()
def temporal_loss(current,previous,y,yp,flow,mask):
    ph,inside=warp(previous,flow);py,_=warp(yp,flow);valid=mask*inside.float()
    error=((current-ph)-(y-py)).abs().mean(1,keepdim=True)
    return (error*valid).sum()/valid.sum().clamp_min(1)
