import os as _release_os
from env import *
import time,numpy as np,torch
from fusion_core import FeatureBuilder
from evaluate import load_nets
from metrics_core import write_csv
def main():
    torch.set_num_threads(4);models=json.loads((ROOT/'models_frozen.json').read_text());nets=load_nets({k:v for k,v in models.items() if k in ['Rec_Best','Per_Best','Temporal_Best']});c=next(c for c in load_manifest()['clips'] if c['group']=='REDS' and c['id']=='000');builder=FeatureBuilder(c);f,_,_=builder.features(59);rows=[]
    with torch.inference_mode():
        for name,net in nets.items():
            for _ in range(5):net(f[None])
            torch.cuda.synchronize();start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);timings=[]
            for _ in range(30):start.record();net(f[None]);end.record();end.synchronize();timings.append(start.elapsed_time(end))
            wall=[]
            for frame in range(60,70):
                torch.cuda.synchronize();t=time.perf_counter();features,_,_=builder.features(frame);net(features[None]);torch.cuda.synchronize();wall.append(1000*(time.perf_counter()-t))
            rows.append({'method':name,'GPU':torch.cuda.get_device_name(),'precision':'FP32','HR_height':builder.h,'HR_width':builder.w,'batch':1,'parameters':sum(p.numel() for p in net.parameters()),'gate_only_mean_ms':float(np.mean(timings)),'gate_only_median_ms':float(np.median(timings)),'cached_branches_feature_preparation_and_gate_mean_ms':float(np.mean(wall)),'excludes':'BasicVSR++, TecoGAN, SPyNet estimation, disk IO and PNG encoding; not end-to-end FPS'})
    for r in rows:
        r.pop('excludes',None)
        r['gate_only_scope']='Prebuilt input tensor; excludes feature preparation, branch inference, flow estimation and all IO'
        r['feature_plus_gate_scope']='File-backed branch caches and cached flow; includes feature preparation, registration and possible cache IO/page faults; excludes branch/flow inference and PNG saving'
        r['comparison_limit']='Feature-plus-gate timings depend on cache state and order; do not use as a method speed ranking or end-to-end FPS'
    write_csv(ROOT/'reports/fusion_latency.csv',rows);write_json(ROOT/'reports/fusion_latency.json',rows);print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
