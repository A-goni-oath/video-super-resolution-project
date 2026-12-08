import os as _release_os
from env import *
import torch,numpy as np,cv2,lpips
import torch.nn.functional as F
from metrics_core import quality,lpips_scores,write_csv
def main():
    torch.set_num_threads(4);c=next(c for c in load_manifest()['clips'] if c['group']=='validation');b=np.load(branch_file(c,'B'),mmap_mode='r');g=np.load(branch_file(c,'G'),mmap_mode='r');indices=[10,30,50,70,90];model=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False);rows=[]
    for t in indices:
        gt=cv2.imread(str(DATA/c['gt'][t]))[:,:,::-1].copy();raw=np.array(g[t]);x=torch.from_numpy(raw.transpose(2,0,1).copy()).cuda().float()[None]/255;_,_,h,w=x.shape;yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij');grid=torch.stack((xx,yy),-1)[None]+torch.tensor([-3/(w-1),-3/(h-1)],device='cuda');reg=F.grid_sample(x,grid,mode='bicubic',padding_mode='border',align_corners=True).clamp(0,1);registered=np.rint(reg[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8);arrays=[np.array(b[t]),raw,registered];ps,ss=quality(arrays,gt);lp=lpips_scores(model,arrays,[gt]*3)
        for i,n in enumerate(['BasicVSRPP','TecoGAN_raw','TecoGAN_registered']):rows.append({'method':n,'validation_frame':t,'RGB_crop_border':0,'PSNR':ps[i],'SSIM':ss[i],'LPIPS':lp[i]})
    summary={n:{k:float(np.mean([r[k] for r in rows if r['method']==n])) for k in ['PSNR','SSIM','LPIPS']} for n in ['BasicVSRPP','TecoGAN_raw','TecoGAN_registered']};write_json(ROOT/'reports/registration_preview.json',{'validation_only':True,'frames':indices,'sampling_source_offset_HR':[-1.5,-1.5],'scores':summary});write_csv(ROOT/'reports/registration_preview.csv',rows);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
