"""FID, comparison table, and figures for fixed detail-residual optimization."""
import os as _release_os
from pathlib import Path
import sys
import json
import csv
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import torch

P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
ROOT=P/'metrics/adaptive_hybrid_detail_v2'
import evaluate_fid_reds4 as fid

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    fid.METHODS=('DetailHybridV2',)
    fid.method_dir=lambda method,seq:P/f'results/adaptive_hybrid_detail_v2/REDS_{seq}'
    sys.argv=['evaluate_fid_reds4','--methods','DetailHybridV2','--output-dir',str(ROOT/'fid')]
    fid.main()
    new=next(r for r in read(ROOT/'summary.csv') if r['split']=='all_REDS4')
    new={k:float(new[k]) for k in ['psnr','ssim','lpips','tlpips','gt_twe','warp_mae']}
    new['fid']=float(read(ROOT/'fid/fid_summary.csv')[0]['fid'])
    base=read(P/'metrics/results_REDS4/REDS4_complete_mandatory_metrics_with_adaptive.csv')
    rows=[]
    for r in base:
        if r['method'] in ['EDVR','TecoGAN','AdaptiveHybrid']:
            rows.append({'method':r['method'],**{k:float(r[k]) for k in ['psnr','ssim','lpips','fid','tlpips']},'gt_twe':float(r['gt_twe_supplementary']),'warp_mae':float(r['warp_mae_supplementary'])})
    rows.append({'method':'DetailHybridV2',**new})
    with (ROOT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for col,s in enumerate(['000','011','015','020']):
        f='00000050.png'
        for row,folder in enumerate([P/f'results/adaptive_hybrid/REDS_{s}/AdaptiveHybrid',P/f'results/adaptive_hybrid_detail_v2/REDS_{s}']):
            im=cv2.imread(str(folder/f));axes[row,col].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
            if row==0:axes[row,col].set_title(f'REDS {s}, frame 50')
            if col==0:axes[row,col].set_ylabel(['Original Hybrid','Detail Hybrid V2'][row])
    fig.tight_layout();fig.savefig(ROOT/'visual_comparison.png',dpi=140);plt.close(fig)
    ff=Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'))
    subprocess.run([str(ff),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(P/'results/wild_video/detail_hybrid_v2/wild_01/%08d.png'),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(P/'videos/wild_video/DetailHybridV2.mp4')],check=True)
    print(json.dumps(rows,indent=2),flush=True)

if __name__=='__main__':main()
