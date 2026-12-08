"""Meaningful numerical checks before the full sample evaluation."""
import os as _release_os
from pathlib import Path
import sys,time,json,sqlite3
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'downloads/opencv_region_runtime'));sys.path.insert(0,str(P/'src'))
import cv2,numpy as np
from basicsr.metrics import calculate_ssim
from hpc_ssim import ssim_rgb
from hpc_quality_cuda import quality_batch
import torch
from hpc_sample_variants import recipes,MAIN
def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);data=P.parent/'project1_video_sr';checks=[]
    for source,target in [(data/'val_sharp_bicubic/000/00000000.png',data/'val_sharp/000/00000000.png'),(data/'vimeo90k_test/low_resolution/00001/0266/im4.png',data/'vimeo90k_test/target/00001/0266/im4.png')]:
        b=cv2.imread(str(target));low=cv2.imread(str(source));a=cv2.resize(low,(b.shape[1],b.shape[0]),interpolation=cv2.INTER_CUBIC)
        for aa in [a,b,np.clip(a.astype(np.int16)+7,0,255).astype(np.uint8)]:
            start=time.perf_counter();expected=calculate_ssim(aa,b,crop_border=0,test_y_channel=False);reference_time=time.perf_counter()-start
            start=time.perf_counter();actual=ssim_rgb(aa,b);fast_time=time.perf_counter()-start
            assert abs(actual-expected)<1e-10,(actual,expected)
            _,gpu=quality_batch([aa],[b]);assert abs(gpu[0]-expected)<1e-10
            checks.append({'shape':list(b.shape),'reference':expected,'separable':actual,'CUDA_float64':gpu[0],'absolute_error':abs(actual-expected),'CUDA_absolute_error':abs(gpu[0]-expected),'reference_seconds':reference_time,'separable_seconds':fast_time})
    db=sqlite3.connect(P/'metrics/hpc_samples/smoke_both/scores.sqlite')
    for ds,n,pairs in [('REDS-sample',5,4),('Vimeo-LR',1,0)]:
        rows=db.execute("SELECT method,n,quality,temporal FROM scores WHERE dataset=? AND method!='GT'",(ds,)).fetchall()
        assert len(rows)==len(recipes())==49
        for method,count,q,t in rows:assert count==len(json.loads(q))==n and len(json.loads(t))==pairs,method
    final=sqlite3.connect(P/'metrics/hpc_samples/smoke_final/scores.sqlite');maximum={'psnr':0.,'ssim':0.}
    for ds,clip,n,q in final.execute("SELECT dataset,clip,method,quality FROM scores WHERE method!='GT'"):
        reference=json.loads(db.execute('SELECT quality FROM scores WHERE dataset=? AND clip=? AND method=?',(ds,clip,n)).fetchone()[0])
        for a,b in zip(json.loads(q),reference):
            for key in maximum:maximum[key]=max(maximum[key],abs(a[key]-b[key]));assert abs(a[key]-b[key])<1e-10
    payload={'main_methods':len(MAIN),'all_experiments':len(recipes()),'smoke_REDS_GT_frames':5,'smoke_Vimeo_center_frames':1,'49_configurations_both_datasets_passed':True,'ssim_separable_checks':checks,'maximum_ssim_error':max(c['absolute_error'] for c in checks),'maximum_CUDA_vs_CPU_smoke_metric_errors':maximum,'full_evaluation_complete':False}
    (P/'metrics/hpc_samples/smoke_verification.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2),flush=True)
if __name__=='__main__':main()
