"""GT-free motion residuals; these are not tLPIPS or reconstruction accuracy."""
import os as _release_os
from env import *
import torch,numpy as np,gc
from fusion_core import FeatureBuilder,warp
from evaluate import load_nets,predictions
from metrics_core import write_csv
def main():
    torch.set_num_threads(4);registry=json.loads((ROOT/'models_frozen.json').read_text());nets=load_nets({k:v for k,v in registry.items() if k in ['Rec_Best','Per_Best','Temporal_Best']});summaries=[];raw=[]
    for c in [c for c in load_manifest()['clips'] if c['group'].startswith('Wild')]:
        while not branch_file(c,'B').exists() or not branch_file(c,'G').exists() or not flow_file(c).exists():time.sleep(5)
        builder=FeatureBuilder(c);previous=None;scores={};alphasum={}
        for t in range(c['frames']):
            f,flow,valid=builder.features(t);images,alpha=predictions(builder,t,f,nets)
            for name,value in alpha.items():alphasum.setdefault(name,[]).append(float(value.mean()))
            if previous is not None:
                for name,im in images.items():
                    cur=torch.from_numpy(im.transpose(2,0,1).copy()).cuda().float()/255;prev=torch.from_numpy(previous[name].transpose(2,0,1).copy()).cuda().float()/255;warped,_=warp(prev,flow);value=float(((cur-warped).abs().mean(0,keepdim=True)*valid).sum()/valid.sum().clamp_min(1)) if bool(valid.any()) else None;scores.setdefault(name,[]).append(value);raw.append({'dataset':c['group'],'method':name,'frame':t,'warp_mae':value if value is not None else 'N/A','valid_fraction':float(valid.mean())})
            previous=images
            if t%25==0:write_json(ROOT/'wild_progress.json',{'dataset':c['group'],'completed':t+1,'total':c['frames']})
        for name,values in scores.items():
            available=[v for v in values if v is not None];summaries.append({'dataset':c['group'],'method':name,'clips':1,'frames':c['frames'],'temporal_pairs':len(values),'flow_valid_pairs':len(available),'psnr':'N/A','ssim':'N/A','lpips':'N/A','fid':'N/A','tlpips':'N/A','temporal_residual_L1':'N/A','warp_mae':float(np.mean(available)) if available else 'N/A','alpha_mean':float(np.mean(alphasum[name])) if name in alphasum else 'N/A'})
        del builder,previous,f,images,alpha;gc.collect();print('GT-free Wild evaluation complete',c['group'],flush=True)
    write_csv(ROOT/'reports/Wild_GT_free_summary.csv',summaries);write_csv(ROOT/'reports/Wild_GT_free_pairs.csv',raw);write_json(ROOT/'reports/Wild_GT_free_summary.json',summaries)
if __name__=='__main__':main()
