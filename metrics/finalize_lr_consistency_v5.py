"""Assemble development sensitivity and external pilot evidence."""
import os as _release_os
from pathlib import Path
import csv,json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));M=P/'metrics/lr_consistency_v5';R=P/'results/lr_consistency_v5'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    residual=read(M/'lr_residual.csv');summary=[]
    for method in sorted(set(r['method'] for r in residual)):
        rows=[r for r in residual if r['method']==method]
        before=np.mean([float(r['before_lr_mae']) for r in rows]);after=np.mean([float(r['after_lr_mae']) for r in rows])
        summary.append({'method':method,'before_LR_MAE':float(before),'after_LR_MAE':float(after),'reduction_percent':float((before-after)/before*100)})
    (M/'residual_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    selections=json.loads((M/'vimeo_selection.json').read_text())['clips']
    fig,axes=plt.subplots(4,3,figsize=(12,10))
    for col,clip in enumerate([selections[0],selections[5],selections[-1]]):
        root=R/'vimeo'/clip.replace('/','_')
        paths=[root/'EDVR.png',root/'V2.png',root/'V5.png',Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'vimeo90k_test'))/'target'/clip/'im4.png']
        for row,path in enumerate(paths):
            im=cv2.imread(str(path));axes[row,col].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
            if row==0:axes[row,col].set_title(clip)
            if col==0:axes[row,col].set_ylabel(['EDVR','V2','V5, lambda=0.5','GT'][row])
    fig.tight_layout();fig.savefig(M/'vimeo_comparison.png',dpi=180);plt.close(fig)
    rows=read(M/'vimeo_per_center_frame.csv')
    fig,ax=plt.subplots(figsize=(11,4))
    delta=[float(next(r['psnr'] for r in rows if r['clip']==c and r['method']=='V5'))-float(next(r['psnr'] for r in rows if r['clip']==c and r['method']=='V2')) for c in selections]
    ax.bar(range(12),delta);ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(12),selections,rotation=60,ha='right');ax.set_ylabel('V5 minus V2 PSNR (dB)');ax.set_title('Fixed lambda=0.5 | deterministic 12-clip Vimeo pilot')
    fig.tight_layout();fig.savefig(M/'vimeo_per_clip_improvement.png',dpi=160);plt.close(fig)
    print('LR residual summaries:',json.dumps(summary),flush=True)
if __name__=='__main__':main()
