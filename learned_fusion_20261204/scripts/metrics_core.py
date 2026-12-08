import os as _release_os
from env import *
import csv,math
import cv2,numpy as np,torch
import torch.nn.functional as F
import lpips
def tensor(images):return torch.from_numpy(np.stack(images).transpose(0,3,1,2).copy()).cuda()
@torch.no_grad()
def quality(images,gt):
    ps=[];ss=[];k=torch.from_numpy(cv2.getGaussianKernel(11,1.5).reshape(-1)).cuda()
    for start in range(0,len(images),2):
        a=tensor(images[start:start+2]).double();b=tensor([gt]*len(a)).double()
        mse=(a-b).square().mean((1,2,3));ps.extend((10*torch.log10(255**2/mse)).cpu().tolist())
        stats=torch.cat((a,b,a*a,b*b,a*b),1);n=stats.shape[1]
        filtered=F.conv2d(stats,k.reshape(1,1,11,1).repeat(n,1,1,1),groups=n);filtered=F.conv2d(filtered,k.reshape(1,1,1,11).repeat(n,1,1,1),groups=n)
        ma,mb,ea,eb,eab=filtered.chunk(5,1);aa=ma*ma;bb=mb*mb;ab=ma*mb
        s=((2*ab+6.5025)*(2*(eab-ab)+58.5225))/((aa+bb+6.5025)*(ea-aa+eb-bb+58.5225));ss.extend(s.mean((1,2,3)).cpu().tolist())
    return ps,ss
@torch.no_grad()
def lpips_scores(model,a,b):
    result=[]
    for start in range(0,len(a),4):result+=model(tensor(a[start:start+4]).float()/127.5-1,tensor(b[start:start+4]).float()/127.5-1).flatten().cpu().tolist()
    return result

@torch.no_grad()
def perceptual_features(model,images):
    """Reuse the frozen LPIPS feature encoding for quality and adjacent-pair metrics."""
    result=[]
    for start in range(0,len(images),4):
        x=tensor(images[start:start+4]).float()/127.5-1
        if model.version=='0.1':x=model.scaling_layer(x)
        encoded=[lpips.normalize_tensor(v) for v in model.net(x)]
        result.extend([tuple(v[i] for v in encoded) for i in range(len(x))])
    return result

@torch.no_grad()
def perceptual_distances(model,left,right):
    values=[]
    for start in range(0,len(left),4):
        aa=left[start:start+4];bb=right[start:start+4];total=None
        for k in range(model.L):
            diff=torch.stack([a[k]-b[k] for a,b in zip(aa,bb)]).square()
            v=model.lins[k](diff).mean((2,3),keepdim=True)
            total=v if total is None else total+v
        values.extend(total.flatten().cpu().tolist())
    return values
@torch.no_grad()
def fid_features(model,images):
    return np.concatenate([model(tensor(images[i:i+8]))[0].cpu().numpy() for i in range(0,len(images),8)])
def write_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for _ in range(10):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.1)

