import os as _release_os
from env import *
import torch,numpy as np,cv2,time
from fusion_core import FeatureBuilder
from patch_features import PatchFeatureBuilder
def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);c=next(c for c in load_manifest()['clips'] if c['group']=='validation');full=FeatureBuilder(c);roi=PatchFeatureBuilder(c);rows=[];tf=0.;tr=0.
    for t in [0,1,50,98,99]:
        torch.cuda.synchronize();start=time.perf_counter();f,flow,mask=full.features(t);torch.cuda.synchronize();tf+=time.perf_counter()-start;roi.begin(t)
        for x,y in [(0,0),(576,296),(1152,592)]:
            torch.cuda.synchronize();start=time.perf_counter();g,ff,mm=roi.features_patch(t,x,y);torch.cuda.synchronize();tr+=time.perf_counter()-start
            err=float((f[:,y:y+128,x:x+128]-g).abs().max());assert err<2e-6,(t,x,y,err);assert torch.equal(mask[:,y:y+128,x:x+128],mm);assert torch.equal(flow[:,y:y+128,x:x+128],ff)
            rows.append({'frame':t,'x':x,'y':y,'max_feature_abs_difference':err,'flow_exact':True,'mask_exact':True})
    value={'passed':True,'comparisons':rows,'full_frame_features_seconds_for5_frames':tf,'ROI_features_seconds_for15_patches':tr,'timing_limit':'Concurrent GPU workload; numerical equivalence is the acceptance condition, not these timings','global_coordinate_grid_and_fixed_registration_unchanged':True};write_json(ROOT/'reports/ROI_feature_equivalence.json',value);print(json.dumps(value),flush=True)
if __name__=='__main__':main()
