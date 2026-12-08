"""Merge frozen V5 metrics, produce final comparison and wild videos."""
import os as _release_os
from pathlib import Path
import csv,json,subprocess,sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));M=P/'metrics/lr_consistency_v5/REDS4';R=P/'results/lr_consistency_v5'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    v5=read(M/'summary_without_fid.csv')[0];v5['fid']=float(read(M/'fid/fid_summary.csv')[0]['fid'])
    write(M/'complete_metrics.csv',[v5])
    compare=read(P/'metrics/adaptive_hybrid_detail_v2/comparison.csv')
    fields=['method','psnr','ssim','lpips','fid','tlpips','gt_twe','warp_mae']
    compare.append({k:v5[k] for k in fields});write(M/'comparison.csv',compare)
    master=read(P/'metrics/project_audit/all_methods_REDS4.csv')
    for summary_path,split,fidkey in [(P/'metrics/region_hybrid_v3/summary.csv','all_400','fid_400frames'),(P/'metrics/tracked_protection_v4/comparison.csv','all_400','fid_400')]:
        for row in read(summary_path):
            if row['split']!=split or row['method'] in [x['method'] for x in master]:continue
            master.append({'method':row['method'],'frame_count':400,'temporal_pair_count':396,**{k:row[k] for k in ['psnr','ssim','lpips','tlpips']},'fid':row[fidkey],'tlpips_x100':float(row['tlpips'])*100,'gt_twe_supplementary':row['gt_twe'],'warp_mae_supplementary':row['warp_mae']})
    master=[r for r in master if r['method']!='LRConsistencyV5']
    master.append({'method':'LRConsistencyV5','frame_count':400,'temporal_pair_count':396,**{k:v5[k] for k in ['psnr','ssim','lpips','fid','tlpips']},'tlpips_x100':float(v5['tlpips'])*100,'gt_twe_supplementary':v5['gt_twe'],'warp_mae_supplementary':v5['warp_mae']})
    write(M/'all_methods_REDS4_latest.csv',master)
    residual=read(M/'per_frame_lr_residual.csv');before=np.mean([float(r['before_lr_mae']) for r in residual]);after=np.mean([float(r['after_lr_mae']) for r in residual])
    payload={'protocol':json.loads((M/'protocol.json').read_text()),'metrics':v5,'mean_LR_MAE_before':float(before),'mean_LR_MAE_after':float(after),'LR_MAE_reduction_percent':float((before-after)/before*100),'master_table_notes':'V3/V4 flow metrics use their isolated OpenCV4 evaluation; V2/V5 use OpenCV5. Preserve source protocols when interpreting tiny differences.'}
    (M/'complete_results.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(3,3,figsize=(14,9))
    for c,seq in enumerate(['000','011','015']):
        paths=[P/f'results/adaptive_hybrid_detail_v2/REDS_{seq}/00000050.png',R/f'REDS_{seq}/BP_050/00000050.png',Path((Path(_release_os.environ["VSR_DATA_ROOT"])))/f'val_sharp/{seq}/00000050.png']
        for row,path in enumerate(paths):
            im=cv2.imread(str(path));axes[row,c].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));axes[row,c].set_xticks([]);axes[row,c].set_yticks([])
            if row==0:axes[row,c].set_title(f'REDS {seq}, frame 50')
            if c==0:axes[row,c].set_ylabel(['V2','V5, lambda=0.5','GT'][row])
    fig.tight_layout();fig.savefig(M/'reds4_comparison.png',dpi=160);plt.close(fig)
    ff=Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'));vd=P/'videos/wild_video'
    subprocess.run([str(ff),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(R/'wild/Frames/%08d.png'),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(vd/'LRConsistencyV5.mp4')],check=True)
    args=[str(ff),'-hide_banner','-loglevel','error','-y']
    names=['OriginalCapture','EDVR','DetailHybridV2','LRConsistencyV5']
    for n in names:args+=['-i',str(vd/f'{n}.mp4')]
    filt=[]
    for i,n in enumerate(names):filt.append(f"[{i}:v]scale=640:360,drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='{n}':x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.65[v{i}]")
    filt.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|640_0|0_360|640_360[out]')
    args+=['-filter_complex',';'.join(filt),'-map','[out]','-an','-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(vd/'comparison_V2_V5.mp4')];subprocess.run(args,check=True)
    print(json.dumps(payload,indent=2),flush=True)
if __name__=='__main__':main()
