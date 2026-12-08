"""Exercise the real FID backend on synthetic pixels; no validation/test scores used."""
import os as _release_os
from env import *
import numpy as np,torch,hashlib
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_fid import fid_features_to_statistics,fid_statistics_to_metric,KEY_METRIC_FID
def main():
    torch.set_num_threads(4);torch.manual_seed(2404);model=FeatureExtractorInceptionV3('inception-v3-compat',['2048']).cuda().eval()
    x=torch.randint(0,256,(8,3,256,448),dtype=torch.uint8,device='cuda')
    with torch.inference_mode():features=model(x)[0].cpu()
    assert features.shape==(8,2048) and torch.isfinite(features).all();stat=fid_features_to_statistics(features);shifted={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in stat.items()};shifted['mu']=stat['mu']+.01
    actual=float(fid_statistics_to_metric(stat,shifted,False)[KEY_METRIC_FID]);expected=2048*.01**2;assert abs(actual-expected)<.002,(actual,expected)
    write_json(ROOT/'reports/fid_preflight.json',{'actual_FID':actual,'analytic_expected_mean_shift_FID':expected,'tolerance':.002,'features':list(features.shape),'uses_synthetic_random_pixels_only':True,'weights_download_or_cache_load_and_real_covariance_backend':True})
    print('FID backend ready',actual,expected,flush=True)
if __name__=='__main__':main()
