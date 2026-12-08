"""One-step LR consistency back-projection; development uses REDS000 only."""
import os as _release_os
from pathlib import Path
import sys,json
import cv2,numpy as np,torch,lpips
from adaptive_hybrid import read_float_bgr,save_png
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));sys.path.insert(0,str(P/'metrics'))
from basicsr.utils.matlab_functions import imresize
from evaluate_adaptive_hybrid_reds000 import indexed_frames,evaluate_quality,evaluate_tlpips,evaluate_flow_metrics,write_csv
D=Path((Path(_release_os.environ["VSR_DATA_ROOT"])));R=P/'results/lr_consistency_v5';M=P/'metrics/lr_consistency_v5'

def project(hr,lr,strength=.5):
    """Approximate bicubic degradation; no GT is used in the correction."""
    low=imresize(hr,.25,antialiasing=True)
    if low.shape!=lr.shape:raise ValueError('LR shape does not match scale four')
    correction=imresize(lr-low,4,antialiasing=True)
    return np.clip(hr+strength*correction,0,1)

def main():
    M.mkdir(parents=True,exist_ok=True)
    protocol={'development':'REDS000 only','strengths':[.25,.5,1.0],'frozen_external_strength':.5,'operator':'BasicSR MATLAB-style antialiased bicubic; one back-projection step','external_selection':'12 equally spaced indices from Vimeo sep_testlist.txt, determined before metrics','external_GT':'center im4 only; no GT temporal metrics or small-sample FID'}
    (M/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    base=indexed_frames(P/'results/adaptive_hybrid_detail_v2/REDS_000');lr=indexed_frames(D/'val_sharp_bicubic/000');gt=indexed_frames(D/'val_sharp/000');ids=sorted(gt)
    methods={'V2':base};consistency=[]
    for strength in [.25,.5,1.0]:
        name=f'BP_{int(strength*100):03d}';folder=R/'REDS000'/name;folder.mkdir(parents=True,exist_ok=True)
        for i,f in enumerate(ids):
            a,l=read_float_bgr(base[f]),read_float_bgr(lr[f]);out=project(a,l,strength);save_png(folder/f'{f}.png',out)
            saved=read_float_bgr(folder/f'{f}.png')
            consistency.append({'method':name,'frame':f,'before_lr_mae':float(np.mean(np.abs(imresize(a,.25)-l))),'after_lr_mae':float(np.mean(np.abs(imresize(saved,.25)-l)))})
        methods[name]=indexed_frames(folder);print('Generated',name,flush=True)
    model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval()
    q,qr=evaluate_quality(ids,gt,methods,model,torch.device('cuda'))
    t,tr=evaluate_tlpips(ids,gt,methods,model,torch.device('cuda'))
    fl,fr=evaluate_flow_metrics(ids,gt,methods)
    scores=[{'method':n,**q[n],**t[n],**fl[n]} for n in methods]
    for name,rows in [('development_summary',scores),('development_quality',qr),('development_tlpips',tr),('development_flow',fr),('lr_residual',consistency)]:write_csv(M/f'{name}.csv',rows)
    print(json.dumps(scores,indent=2),flush=True)
if __name__=='__main__':main()
