"""Produce seven-method defect figures and the final wild-video experiment."""
import os as _release_os
from pathlib import Path
import sys
import json
import subprocess
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from adaptive_hybrid import calculate_maps, collect_frames, read_float_bgr, save_png

P = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
FIG = P / 'visualization' / 'extension_complete'
FF = Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'))
FIG.mkdir(parents=True, exist_ok=True)

def rgb(path):
    im = cv2.imread(str(path))
    if im is None:
        raise OSError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def savefig(fig, name):
    fig.savefig(FIG / (name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(FIG / (name+'.pdf'), bbox_inches='tight')
    plt.close(fig)

def defect_figures():
    frame = '00000089'
    root = P/'results/adaptive_hybrid/REDS_000'
    paths = {
        'GT': DATA/'val_sharp/000'/f'{frame}.png',
        'EDVR': P/'third_party/BasicSR/results/course_EDVR_REDS1_x4/visualization/REDS4/000'/f'{frame}_course_EDVR_REDS1_x4.png',
        'TecoGAN': P/'results/tecogan/REDS_000'/f'output_{frame}.png',
        'Risk Map': root/'RiskMap'/f'{frame}.png',
        'Fixed Blend (35%)': root/'FixedBlend_035'/f'{frame}.png',
        'Adaptive Hybrid': root/'AdaptiveHybrid'/f'{frame}.png',
        'Adaptive + Temporal': root/'AdaptiveHybrid_Temporal'/f'{frame}.png',
    }
    images = {k:rgb(v) for k,v in paths.items()}
    # Matched crops across methods; coordinates remain in the original image.
    crops = {
        'Head / silhouette': (700,140,1020,460),
        'Clothing details': (680,330,1000,650),
        'Regular structures': (80,180,400,500),
        'Moving person / legs': (700,370,1020,690),
    }
    fig, axes = plt.subplots(7,4,figsize=(15,23))
    for row,(method,im) in enumerate(images.items()):
        for col,(label,box) in enumerate(crops.items()):
            x1,y1,x2,y2=box
            axes[row,col].imshow(im[y1:y2,x1:x2]); axes[row,col].set_xticks([]); axes[row,col].set_yticks([])
            if row==0: axes[row,col].set_title(label,fontsize=12)
            if col==0: axes[row,col].set_ylabel(method,rotation=0,ha='right',va='center',labelpad=10)
    fig.suptitle('REDS 000, frame 00000089 | matched crops across seven methods\nRisk map: blue = low heuristic risk, red = high heuristic risk',fontsize=14)
    fig.subplots_adjust(left=.15,right=.99,top=.95,bottom=.01,wspace=.03,hspace=.035)
    savefig(fig,'seven_methods_detail_crops')
    fig,axes=plt.subplots(4,2,figsize=(15,18))
    for ax,(method,im) in zip(axes.flat,images.items()):
        ax.imshow(im); ax.set_title(method); ax.axis('off')
        if method=='GT':
            for label,box in crops.items():
                x1,y1,x2,y2=box; ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='yellow',linewidth=1))
    axes.flat[-1].axis('off')
    fig.tight_layout(); savefig(fig,'seven_methods_full')
    (FIG/'crop_manifest.json').write_text(json.dumps({'sequence':'000','frame':89,'crops':crops,'temporal':'Farneback history weight 0.7; negative ablation','risk':'heuristic disagreement plus edge map, not calibrated uncertainty'},indent=2),encoding='utf-8')

def encode(folder,pattern,dest):
    subprocess.run([str(FF),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(folder/pattern),'-c:v','libx264','-preset','medium','-crf','12','-pix_fmt','yuv420p',str(dest)],check=True)

def wild():
    e=collect_frames(P/'third_party/BasicSR/results/course_EDVR_wild01_x4/visualization/REDS4/wild_01')
    t=collect_frames(P/'results/wild_video/tecogan/wild_01')
    if set(e)!=set(t): raise ValueError('Wild frame IDs differ')
    out=P/'results/wild_video/adaptive_hybrid/wild_01'
    riskdir=P/'results/wild_video/adaptive_hybrid_risk/wild_01'
    out.mkdir(parents=True,exist_ok=True);riskdir.mkdir(parents=True,exist_ok=True)
    for i,f in enumerate(sorted(e)):
        h,r,a,stats=calculate_maps(read_float_bgr(e[f]),read_float_bgr(t[f]),.7,.3,.35,99.)
        save_png(out/f'{f}.png',h)
        if not cv2.imwrite(str(riskdir/f'{f}.png'),cv2.applyColorMap(np.rint(r*255).astype(np.uint8),cv2.COLORMAP_TURBO)): raise OSError(f)
        if i%50==0: print('Wild:',i+1,'/',len(e),flush=True)
    vd=P/'videos/wild_video'
    encode(out,'%08d.png',vd/'AdaptiveHybrid.mp4');encode(riskdir,'%08d.png',vd/'AdaptiveHybrid_RiskMap.mp4')
    names=['OriginalCapture','EDVR','TecoGAN','AdaptiveHybrid']
    args=[str(FF),'-hide_banner','-loglevel','error','-y']
    for name in names: args+=['-i',str(vd/(name+'.mp4'))]
    chains=[]
    for i,name in enumerate(names):
        chains.append(f"[{i}:v]scale=640:360,drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='{name}':x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.65[v{i}]")
    chains.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|640_0|0_360|640_360[out]')
    args+=['-filter_complex',';'.join(chains),'-map','[out]','-an','-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(vd/'comparison_adaptive_hybrid.mp4')]
    subprocess.run(args,check=True)
    fig,axes=plt.subplots(5,3,figsize=(14,14))
    for c,i in enumerate([30,90,150]):
        f=f'{i:08d}'
        paths=[DATA/'wild_video/original_frames/wild_01'/f'{f}.png',e[f],t[f],riskdir/f'{f}.png',out/f'{f}.png']
        for row,path in enumerate(paths):
            axes[row,c].imshow(rgb(path));axes[row,c].set_xticks([]);axes[row,c].set_yticks([])
            if c==0:axes[row,c].set_ylabel(['Original (reference)','EDVR','TecoGAN','Risk Map','AdaptiveHybrid'][row],rotation=0,ha='right',va='center')
            if row==0: axes[row,c].set_title(f'Frame {i}')
    fig.tight_layout();savefig(fig,'wild_adaptive_comparison')
    print('Wild done:',len(e),'frames',flush=True)

if __name__=='__main__':
    defect_figures()
    wild()
