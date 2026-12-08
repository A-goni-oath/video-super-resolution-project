import os as _release_os
from env import *
import torch,numpy as np
from fusion_core import FeatureBuilder,uint8
from metrics_core import quality
def main():
    torch.set_num_threads(4);c=next(c for c in load_manifest()['clips'] if c['group']=='validation');builder=FeatureBuilder(c);rows=[]
    for t in [10,30,50,70,90]:
        builder.clear_old(t);images=[uint8(builder.image(n,t).permute(1,2,0).cpu().numpy()) for n in ['B','G_raw','G']];gt=uint8(builder.gt(t).permute(1,2,0).cpu().numpy());ps,ss=quality(images,gt);rows.append(ps)
    ps=np.mean(rows,axis=0);expected=json.loads((ROOT/'reports/registration_preview.json').read_text())['scores'];assert all(abs(p-expected[n]['PSNR'])<1e-6 for p,n in zip(ps,['BasicVSRPP','TecoGAN_raw','TecoGAN_registered']))
    write_json(ROOT/'reports/calibration_preflight.json',{'frozen_branch_caches_read_from_parent':True,'registered_output_scores_match_diagnostic':True,'mean_PSNR_validation5':ps.tolist(),'GT_used_for_inference':False});print(ps.tolist(),flush=True)
if __name__=='__main__':main()
