"""Summarize matched-runtime region experiments and encode wild results."""
import os as _release_os
from pathlib import Path
import csv,json,sys,subprocess
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));M=P/'metrics/region_hybrid_v3';R=P/'results/region_hybrid_v3'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    seq=read(M/'per_sequence.csv');summary=[]
    for split,sequences in [('development_000',['000']),('follow_up_300',['011','015','020']),('all_400',['000','011','015','020'])]:
        for method in sorted(set(r['method'] for r in seq)):
            rows=[r for r in seq if r['method']==method and r['sequence'] in sequences]
            if len(rows)!=len(sequences):continue
            summary.append({'split':split,'method':method,'frames':len(rows)*100,'pairs':len(rows)*99,**{k:float(np.mean([float(r[k+'_mean']) for r in rows])) for k in ['psnr','ssim','lpips','tlpips','gt_twe','warp_mae']}})
    if (M/'fid/fid_summary.csv').exists():
        fids={r['method']:float(r['fid']) for r in read(M/'fid/fid_summary.csv')}
        fids['DetailHybridV2']=float(read(P/'metrics/adaptive_hybrid_detail_v2/fid/fid_summary.csv')[0]['fid'])
        for row in summary:row['fid_400frames']=fids.get(row['method'],'') if row['split']=='all_400' else ''
    write(M/'summary.csv',summary)
    region=read(M/'region_errors.csv');rr=[]
    for method in sorted(set(r['method'] for r in region)):
        for area in ['FaceMask','TextCandidateMask']:
            for split,sequences in [('development_000',['000']),('all_400',['000','011','015','020'])]:
                rows=[r for r in region if r['method']==method and r['region']==area and r['sequence'] in sequences]
                if not rows:continue
                if split=='all_400' and set(r['sequence'] for r in rows)!=set(sequences):continue
                pixels=sum(int(r['pixels']) for r in rows);sse=sum(float(r['squared_error_sum']) for r in rows)
                rr.append({'split':split,'method':method,'region':area,'covered_frames':len(rows),'pixels':pixels,'psnr':float(10*np.log10(3*pixels/max(sse,1e-15)))})
    write(M/'region_psnr.csv',rr)
    coverage=[]
    for s in ['000','011','015','020','wild']:
        rows=read(R/s/'mask_stats.csv')
        coverage.append({'sequence':s,'frames':len(rows),'frames_with_face':sum(int(r['face_count'])>0 for r in rows),**{k:float(np.mean([float(r[k]) for r in rows])) for k in ['face_fraction','text_candidate_fraction','protection_mean','texture_mean','combined_alpha_mean']}})
    write(M/'mask_coverage.csv',coverage)
    fig,axes=plt.subplots(3,3,figsize=(15,12))
    frame='00000089.png';base=P/'results/adaptive_hybrid_detail_v2/REDS_000'/frame
    views=[('EDVR',P/'third_party/BasicSR/results/course_EDVR_REDS1_x4/visualization/REDS4/000/00000089_course_EDVR_REDS1_x4.png'),('V2 baseline',base),('Face / text candidates',R/'000/ProtectionMask'/frame),('Texture gate',R/'000/TextureMap'/frame),('Protection only',R/'000/V3_Protection'/frame),('Texture only',R/'000/V3_Texture'/frame),('Combined',R/'000/V3_Combined'/frame),('GT',Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000'))/frame)]
    views.insert(6,('Face detector mask',R/'000/FaceMask'/frame))
    for ax,(label,path) in zip(axes.flat,views):
        im=cv2.imread(str(path));ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.set_title(label);ax.axis('off')
    fig.tight_layout();fig.savefig(M/'comparison.png',dpi=150);plt.close(fig)
    ff=Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'))
    subprocess.run([str(ff),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(R/'wild/V3_Combined/%08d.png'),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(P/'videos/wild_video/RegionHybridV3.mp4')],check=True)
    subprocess.run([str(ff),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(R/'wild/V3_Protection/%08d.png'),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(P/'videos/wild_video/ProtectionHybridV3.mp4')],check=True)
    print(json.dumps({'summary':summary,'regions':rr,'coverage':coverage},indent=2),flush=True)
if __name__=='__main__':main()
