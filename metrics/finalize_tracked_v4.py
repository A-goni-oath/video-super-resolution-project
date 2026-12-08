"""Complete FID, comparison table and review artifacts for tracked masks."""
import os as _release_os
from pathlib import Path
import sys,csv,json,subprocess
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evaluate_fid_reds4 as fid
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));M=P/'metrics/tracked_protection_v4';R=P/'results/tracked_protection_v4'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    fid.METHODS=('TrackedProtectionV4',)
    fid.method_dir=lambda method,seq:R/seq/'Frames'
    sys.argv=['fid','--output-dir',str(M/'fid')];fid.main()
    scores=read(M/'per_sequence.csv');base=read(P/'metrics/region_hybrid_v3/per_sequence.csv');summary=[]
    for split,ss in [('development_000',['000']),('follow_up_300',['011','015','020']),('all_400',['000','011','015','020'])]:
        for method,rows in [('V3_Protection',base),('TrackedProtectionV4',scores)]:
            selected=[r for r in rows if r['method']==method and r['sequence'] in ss]
            if len(selected)!=len(ss):raise ValueError('Incomplete sequences')
            row={'split':split,'method':method,'frames':len(ss)*100,'pairs':len(ss)*99,**{k:float(np.mean([float(r[k+'_mean']) for r in selected])) for k in ['psnr','ssim','lpips','tlpips','gt_twe','warp_mae']},'fid_400':''}
            if split=='all_400':
                fp=M/'fid/fid_summary.csv' if method=='TrackedProtectionV4' else P/'metrics/region_hybrid_v3/fid/fid_summary.csv'
                row['fid_400']=float(next(r['fid'] for r in read(fp) if r['method']==method))
            summary.append(row)
    write(M/'comparison.csv',summary)
    frames=[87,88,89,90,91];fig,axes=plt.subplots(4,5,figsize=(16,10))
    for c,i in enumerate(frames):
        f=f'{i:08d}.png'
        paths=[P/'results/region_hybrid_v3/000/ProtectionMask'/f,R/'000/ProtectionMask'/f,P/'results/region_hybrid_v3/000/V3_Protection'/f,R/'000/Frames'/f]
        for r,path in enumerate(paths):
            im=cv2.imread(str(path));axes[r,c].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));axes[r,c].set_xticks([]);axes[r,c].set_yticks([])
            if c==0:axes[r,c].set_ylabel(['V3 mask','Tracked mask','V3 output','V4 output'][r])
            if r==0:axes[r,c].set_title(f'Frame {i}')
    fig.tight_layout();fig.savefig(M/'tracking_comparison.png',dpi=150);plt.close(fig)
    ff=Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'))
    for folder,name in [('Frames','TrackedProtectionV4'),('ProtectionMask','TrackedProtectionV4_Mask')]:
        subprocess.run([str(ff),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(R/f'wild/{folder}/%08d.png'),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(P/f'videos/wild_video/{name}.mp4')],check=True)
    diagnostics=[]
    for s in ['000','011','015','020','wild']:
        rows=read(R/s/'tracking.csv')
        diagnostics.append({'sequence':s,'frames':len(rows),'cut_resets':sum(r['cut_reset']=='True' for r in rows),**{k:float(np.mean([float(r[k]) for r in rows])) for k in ['raw_coverage','tracked_coverage','valid_fraction']}})
    write(M/'tracking_diagnostics.csv',diagnostics)
    (M/'complete.json').write_text(json.dumps({'comparison':summary,'diagnostics':diagnostics},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
