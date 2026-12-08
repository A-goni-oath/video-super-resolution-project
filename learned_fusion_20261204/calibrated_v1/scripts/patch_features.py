"""ROI feature extraction with the same global coordinates, masks and Gaussian support."""
import os as _release_os
from fusion_core import *

class PatchFeatureBuilder(FeatureBuilder):
    def __init__(self,clip):
        super().__init__(clip);self._fields={};self._targets={}
    def begin(self,t):
        self.clear_old(t);self._fields={k:v for k,v in self._fields.items() if min(k)>=t-3 and max(k)<=t+2};self._targets={k:v for k,v in self._targets.items() if t-1<=k<=t}
    def gt(self,t):
        if t not in self._targets:self._targets[t]=super().gt(t)
        return self._targets[t]
    @torch.no_grad()
    def field(self,t,s):
        key=(t,s)
        if key not in self._fields:
            flow=self.back[t-1] if s==t-1 else self.fwd[t];reverse=self.fwd[t-1] if s==t-1 else self.back[t]
            flow=torch.from_numpy(flow).to(self.device);reverse=torch.from_numpy(reverse).to(self.device);rw,inside=warp(reverse,flow);fb=(flow+rw).square().sum(0).sqrt();threshold=.5+.01*(flow.square().sum(0).sqrt()+rw.square().sum(0).sqrt())
            lr,_=warp(self.lr_tensor(s),flow);photo=(self.lr_tensor(t)-lr).abs().mean(0);valid=inside&(fb[None]<threshold[None])&(photo[None]<.1)
            self._fields[key]=(upscale_flow(flow,self.h,self.w),F.interpolate(valid.float()[None],size=(self.h,self.w),mode='nearest')[0])
        return self._fields[key]
    @torch.no_grad()
    def aligned_patch(self,t,s,x,y,p):
        if s<0 or s>=self.n:return torch.zeros(3,p,p,device=self.device),torch.zeros(3,p,p,device=self.device),torch.zeros(1,p,p,device=self.device),torch.zeros(2,p,p,device=self.device)
        full_flow,full_valid=self.field(t,s);flow=full_flow[:,y:y+p,x:x+p];yy,xx=torch.meshgrid(torch.arange(y,y+p,device=self.device,dtype=torch.float32),torch.arange(x,x+p,device=self.device,dtype=torch.float32),indexing='ij');xx=xx+flow[0];yy=yy+flow[1];inside=(xx>=0)&(xx<=self.w-1)&(yy>=0)&(yy<=self.h-1);grid=torch.stack((2*xx/(self.w-1)-1,2*yy/(self.h-1)-1),-1)[None];mask=full_valid[:,y:y+p,x:x+p]*inside[None]
        b=F.grid_sample(self.image('B',s)[None],grid,mode='bilinear',padding_mode='zeros',align_corners=True)[0]*mask;g=F.grid_sample(self.image('G',s)[None],grid,mode='bilinear',padding_mode='zeros',align_corners=True)[0]*mask
        return b,g,mask,flow
    def dog_patch(self,branch,t,x,y,p):
        # Float32 Gaussian sigma2 uses finite support smaller than this 16-pixel halo.
        x0=max(x-16,0);x1=min(x+p+16,self.w);y0=max(y-16,0);y1=min(y+p+16,self.h);a=self.image(branch,t)[:,y0:y1,x0:x1].permute(1,2,0).cpu().numpy();d=cv2.GaussianBlur(a,(0,0),1.)-cv2.GaussianBlur(a,(0,0),2.);d=d[y-y0:y-y0+p,x-x0:x-x0+p]
        return torch.from_numpy(d.transpose(2,0,1).copy()).to(self.device)
    @torch.no_grad()
    def features_patch(self,t,x,y,p=128):
        b=self.image('B',t)[:,y:y+p,x:x+p];g=self.image('G',t)[:,y:y+p,x:x+p];pb,pg,mp,flow=self.aligned_patch(t,t-1,x,y,p);nb,ng,mn,_=self.aligned_patch(t,t+1,x,y,p)
        f=torch.cat((b,g,g-b,pb,pg,nb,ng,mp,mn,self.dog_patch('B',t,x,y,p),self.dog_patch('G',t,x,y,p)),0)
        return f,flow,mp
