"""Fixed detail-only fusion and an auditable REDS4 comparison.

No new parameter search: original risk/alpha and Gaussian sigma=1.5 are fixed
before evaluation. GT is used only for scoring, never for output construction.
"""
import os as _release_os
from pathlib import Path
import sys
import json
import cv2
import numpy as np
import torch
import lpips
from adaptive_hybrid import calculate_maps, collect_frames, read_float_bgr, save_png

P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
sys.path.insert(0,str(P/'metrics'))
from evaluate_adaptive_hybrid_reds000 import (indexed_frames,evaluate_quality,evaluate_tlpips,evaluate_flow_metrics,write_csv)

OUT=P/'metrics/adaptive_hybrid_detail_v2'
DATA=Path((Path(_release_os.environ["VSR_DATA_ROOT"])))

def generate(e,t,folder):
    folder.mkdir(parents=True,exist_ok=True)
    if set(e)!=set(t): raise ValueError('Frame ID mismatch')
    for f in sorted(e):
        a=read_float_bgr(e[f]);b=read_float_bgr(t[f])
        _,_,alpha,_=calculate_maps(a,b,.7,.3,.35,99.)
        residual=b-a
        detail=residual-cv2.GaussianBlur(residual,(0,0),1.5)
        save_png(folder/f'{f}.png',np.clip(a+alpha[...,None]*detail,0,1))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=lpips.LPIPS(net='alex',version='0.1').to(device).eval()
    allq=[];allt=[];allf=[];seqrows=[]
    for seq in ('000','011','015','020'):
        run='course_EDVR_REDS1_x4' if seq=='000' else 'course_EDVR_REDS3_x4'
        ed=P/f'third_party/BasicSR/results/{run}/visualization/REDS4/{seq}'
        te=P/f'results/tecogan/REDS_{seq}'
        dest=P/f'results/adaptive_hybrid_detail_v2/REDS_{seq}'
        generate(collect_frames(ed),collect_frames(te),dest)
        gt=indexed_frames(DATA/f'val_sharp/{seq}')
        methods={'DetailHybridV2':indexed_frames(dest)}
        ids=sorted(gt)
        q,qr=evaluate_quality(ids,gt,methods,model,device)
        t,tr=evaluate_tlpips(ids,gt,methods,model,device)
        f,fr=evaluate_flow_metrics(ids,gt,methods)
        for rows in (qr,tr,fr):
            for row in rows: row['sequence']=seq
        allq+=qr;allt+=tr;allf+=fr
        row={'sequence':seq,**q['DetailHybridV2'],**t['DetailHybridV2'],**f['DetailHybridV2']}
        seqrows.append(row)
        print(json.dumps(row),flush=True)
        write_csv(OUT/'per_sequence.csv',seqrows)
    summary=[]
    for label,seqs in [('development_000',{'000'}),('validation_011_015_020',{'011','015','020'}),('all_REDS4',{'000','011','015','020'})]:
        qr=[r for r in allq if r['sequence'] in seqs];tr=[r for r in allt if r['sequence'] in seqs];fr=[r for r in allf if r['sequence'] in seqs]
        row={'split':label,'method':'DetailHybridV2','frame_count':len(qr),'pair_count':len(tr)}
        for rows,keys in [(qr,['psnr','ssim','lpips']),(tr,['tlpips']),(fr,['gt_twe','warp_mae'])]:
            for key in keys: row[key]=float(np.mean([r[key] for r in rows]))
        summary.append(row)
    write_csv(OUT/'summary.csv',summary)
    write_csv(OUT/'per_frame_quality.csv',allq);write_csv(OUT/'per_pair_tlpips.csv',allt);write_csv(OUT/'per_pair_flow.csv',allf)
    (OUT/'protocol.json').write_text(json.dumps({'sigma':1.5,'alpha_max':.35,'difference_weight':.7,'edge_weight':.3,'temporal_smoothing':False,'formula':'EDVR + alpha * ((TecoGAN-EDVR) - GaussianBlur(TecoGAN-EDVR))','note':'011/015/020 were previously inspected in the project; this is a frozen follow-up validation, not an untouched test set','summary':summary},indent=2),encoding='utf-8')
    generate(collect_frames(P/'third_party/BasicSR/results/course_EDVR_wild01_x4/visualization/REDS4/wild_01'),collect_frames(P/'results/wild_video/tecogan/wild_01'),P/'results/wild_video/detail_hybrid_v2/wild_01')
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__': main()
