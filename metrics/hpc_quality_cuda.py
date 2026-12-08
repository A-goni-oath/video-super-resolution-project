"""Float64 RGB PSNR/SSIM, same valid Gaussian-window equations as BasicSR."""
import os as _release_os
import cv2,numpy as np,torch
import torch.nn.functional as F
def quality_batch(images,references,batch_size=2):
    psnr=[];ssim=[]
    k=torch.from_numpy(cv2.getGaussianKernel(11,1.5).reshape(-1)).cuda()
    with torch.inference_mode():
        for start in range(0,len(images),batch_size):
            def stack(items):return torch.from_numpy(np.stack(items[start:start+batch_size]).transpose(0,3,1,2).copy()).cuda().double()
            a=stack(images);b=stack(references)
            mse=(a-b).square().mean((1,2,3));psnr.extend((10*torch.log10(255**2/mse)).cpu().tolist())
            stats=torch.cat((a,b,a*a,b*b,a*b),1)
            channels=stats.shape[1]
            filtered=F.conv2d(stats,k.reshape(1,1,11,1).repeat(channels,1,1,1),groups=channels)
            filtered=F.conv2d(filtered,k.reshape(1,1,1,11).repeat(channels,1,1,1),groups=channels)
            ma,mb,ea,eb,eab=filtered.chunk(5,1)
            aa=ma*ma;bb=mb*mb;ab=ma*mb
            values=((2*ab+6.5025)*(2*(eab-ab)+58.5225))/((aa+bb+6.5025)*(ea-aa+eb-bb+58.5225))
            ssim.extend(values.mean((1,2,3)).cpu().tolist())
    return psnr,ssim
