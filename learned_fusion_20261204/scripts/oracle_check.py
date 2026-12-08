import os as _release_os
from env import *
import numpy as np,torch,cv2,time
from fusion_core import oracle_alpha,blend,uint8
def main():
    torch.set_num_threads(4);c=next(c for c in load_manifest()['clips'] if c['group']=='validation');start=time.time()
    while not branch_file(c,'B').exists() or not branch_file(c,'G').exists():time.sleep(5)
    b=np.load(branch_file(c,'B'),mmap_mode='r');g=np.load(branch_file(c,'G'),mmap_mode='r');rows=[];numerator=0.;denominator=0.
    for t in range(len(b)):
        def tensor(a):return torch.from_numpy(np.array(a).transpose(2,0,1).copy()).cuda().float()/255
        y=tensor(cv2.imread(str(DATA/c['gt'][t]))[:,:,::-1]);bb=tensor(b[t]);gg=tensor(g[t]);alpha=oracle_alpha(bb,gg,y);h=blend(bb,gg,alpha)
        mb=float((bb-y).square().mean());mo=float((h-y).square().mean());assert mo<=mb+1e-9
        numerator+=float(((gg-bb)*(y-bb)).double().sum());denominator+=float((gg-bb).double().square().sum())
        rows.append({'frame':t,'BPP_psnr':-10*np.log10(mb),'Oracle_continuous_psnr':-10*np.log10(mo),'oracle_alpha_mean':float(alpha.mean()),'oracle_nonzero_fraction':float((alpha>.001).float().mean()),'BPP_mse':mb,'Oracle_mse':mo})
    result={'dataset':'validation/train_sample019, not test data','GT_dependent_oracle_not_deployable':True,'frame_count':len(rows),'BPP_PSNR':float(np.mean([r['BPP_psnr'] for r in rows])),'Oracle_continuous_PSNR':float(np.mean([r['Oracle_continuous_psnr'] for r in rows])),'mean_alpha':float(np.mean([r['oracle_alpha_mean'] for r in rows])),'continuous_bound_note':'Analytic MSE optimum before final 8-bit quantization; not a learned inference result','per_frame':rows}
    result['PSNR_headroom']=result['Oracle_continuous_PSNR']-result['BPP_PSNR'];write_json(ROOT/'reports/oracle_validation.json',result);print(json.dumps({k:v for k,v in result.items() if k!='per_frame'}),flush=True)
    write_json(ROOT/'constant_alpha.json',{'alpha':float(np.clip(numerator/max(denominator,1e-12),0,1)),'selected_on':'validation/train_sample019 only','role':'strong constant-blend control; fixed unchanged for all test clips'})
if __name__=='__main__':main()
