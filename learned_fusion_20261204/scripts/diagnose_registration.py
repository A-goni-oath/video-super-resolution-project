"""Validation-only fixed output-grid calibration diagnostic, never test-driven."""
import os as _release_os
from env import *
import torch,numpy as np,cv2
import torch.nn.functional as F
from metrics_core import write_csv
def main():
    torch.set_num_threads(4);c=next(c for c in load_manifest()['clips'] if c['group']=='validation');indices=[10,30,50,70,90];inputs={k:np.load(branch_file(c,k),mmap_mode='r') for k in ['B','G']};target=np.stack([cv2.imread(str(DATA/c['gt'][t]))[:,:,::-1].copy() for t in indices]);y=torch.from_numpy(target.transpose(0,3,1,2).copy()).cuda().float()/255;n,_,h,w=y.shape;yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij');base=torch.stack((xx,yy),-1)[None].expand(n,-1,-1,-1);rows=[];summary={}
    for branch in ['B','G']:
        x=torch.from_numpy(np.stack([inputs[branch][t] for t in indices]).transpose(0,3,1,2).copy()).cuda().float()/255
        for dy in np.arange(-2,2.01,.5):
            for dx in np.arange(-2,2.01,.5):
                grid=base+torch.tensor([2*dx/(w-1),2*dy/(h-1)],device='cuda',dtype=torch.float32);shifted=F.grid_sample(x,grid,mode='bicubic',padding_mode='border',align_corners=True).clamp(0,1);mse=(shifted[:,:,16:-16,16:-16]-y[:,:,16:-16,16:-16]).square().mean((1,2,3));score=float((-10*torch.log10(mse)).mean());rows.append({'branch':branch,'sample_source_dx_HR':float(dx),'sample_source_dy_HR':float(dy),'validation_frames':indices,'crop_border_for_diagnostic':16,'PSNR':score})
        selected=[r for r in rows if r['branch']==branch];best=max(selected,key=lambda r:r['PSNR']);native=next(r for r in selected if r['sample_source_dx_HR']==r['sample_source_dy_HR']==0);summary[branch]={'native':native,'best':best,'gain_dB':best['PSNR']-native['PSNR']};print(branch,json.dumps(summary[branch]),flush=True)
    write_csv(ROOT/'reports/registration_diagnostic.csv',rows);write_json(ROOT/'reports/registration_diagnostic.json',{'validation_only':True,'not_a_test_score':True,'sampling_convention':'positive displacement samples source to right/down; no per-frame fitting','results':summary})
if __name__=='__main__':main()
