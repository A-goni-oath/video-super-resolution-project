"""Face/text-candidate protection and texture gating ablations.

Text regions are MSER line candidates, not OCR labels. Detection uses EDVR
only; GT never enters mask generation. Parameters are fixed before scoring.
"""
import os as _release_os
from pathlib import Path
import sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'downloads/opencv_region_runtime'))
import cv2
import numpy as np
import torch,lpips
from adaptive_hybrid import calculate_maps,collect_frames,read_float_bgr,save_png
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
sys.path.insert(0,str(P/'metrics'))
from evaluate_adaptive_hybrid_reds000 import indexed_frames,evaluate_quality,evaluate_tlpips,evaluate_flow_metrics,write_csv
DATA=Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
ROOT=P/'results/region_hybrid_v3'
MET=P/'metrics/region_hybrid_v3'
FACE=cv2.CascadeClassifier(str(P/'downloads/opencv_detectors/haarcascade_frontalface_default.xml'))
if FACE.empty():raise RuntimeError('Face detector missing')
MSER=cv2.MSER_create()
MSER.setMinArea(25);MSER.setMaxArea(1800)

def masks(edvr):
    gray=cv2.cvtColor(np.rint(edvr*255).astype(np.uint8),cv2.COLOR_BGR2GRAY)
    small=cv2.resize(gray,(640,360))
    faces=FACE.detectMultiScale(cv2.equalizeHist(small),scaleFactor=1.1,minNeighbors=5,minSize=(15,15))
    fm=np.zeros(gray.shape,np.uint8)
    for x,y,w,h in faces:
        x,y,w,h=[int(v)*2 for v in (x,y,w,h)]
        cv2.rectangle(fm,(max(0,x-w//6),max(0,y-h//6)),(min(1279,x+w+w//6),min(719,y+h+h//6)),255,-1)
    chars=np.zeros(small.shape,np.uint8)
    _,boxes=MSER.detectRegions(small)
    for x,y,w,h in boxes:
        if 5<=h<=35 and 2<=w<=50 and .15<=w/max(h,1)<=2.5:
            chars[y:y+h,x:x+w]=255
    joined=cv2.morphologyEx(chars,cv2.MORPH_CLOSE,np.ones((3,13),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(joined)
    text=np.zeros_like(chars)
    for x,y,w,h,area in stats[1:]:
        if 18<=w<=240 and 6<=h<=45 and 2.5<=w/max(h,1)<=20 and area/(w*h)>.35:
            # Require multiple disconnected character candidates inside a line.
            count=cv2.connectedComponents(chars[y:y+h,x:x+w])[0]-1
            if count>=3:text[y:y+h,x:x+w]=255
    tm=cv2.resize(text,(1280,720),interpolation=cv2.INTER_NEAREST)
    protection=cv2.GaussianBlur(np.maximum(fm,tm).astype(np.float32)/255,(0,0),3)
    g=gray.astype(np.float32)/255
    high=g-cv2.GaussianBlur(g,(0,0),1.5)
    energy=np.sqrt(np.maximum(cv2.GaussianBlur(high*high,(0,0),3),0))
    texture=np.clip(energy/.025,0,1)
    return protection,texture,fm,tm,len(faces)

def inputs(seq):
    if seq=='wild':
        return (P/'third_party/BasicSR/results/course_EDVR_wild01_x4/visualization/REDS4/wild_01',P/'results/wild_video/tecogan/wild_01')
    run='course_EDVR_REDS1_x4' if seq=='000' else 'course_EDVR_REDS3_x4'
    return P/f'third_party/BasicSR/results/{run}/visualization/REDS4/{seq}',P/f'results/tecogan/REDS_{seq}'

def generate(seq,all_variants=False):
    ep,tp=inputs(seq);ef,tf=collect_frames(ep),collect_frames(tp)
    if set(ef)!=set(tf):raise ValueError('Frame mismatch')
    root=ROOT/seq
    names=['V3_Protection','V3_Texture','V3_Combined'] if all_variants else ['V3_Combined']
    for name in names+['ProtectionMask','TextureMap','FaceMask','TextCandidateMask']:(root/name).mkdir(parents=True,exist_ok=True)
    stats=[]
    for i,f in enumerate(sorted(ef)):
        e,t=read_float_bgr(ef[f]),read_float_bgr(tf[f])
        _,_,a,_=calculate_maps(e,t,.7,.3,.35,99)
        protect,texture,face,text,nface=masks(e)
        residual=t-e;detail=residual-cv2.GaussianBlur(residual,(0,0),1.5)
        weights={'V3_Protection':a*(1-protect),'V3_Texture':a*texture,'V3_Combined':a*(1-protect)*texture}
        for name in names:save_png(root/name/f'{f}.png',np.clip(e+weights[name][...,None]*detail,0,1))
        for name,m in [('ProtectionMask',protect),('TextureMap',texture),('FaceMask',face/255.),('TextCandidateMask',text/255.)]:save_png(root/name/f'{f}.png',m)
        stats.append({'sequence':seq,'frame':f,'face_count':nface,'face_fraction':float((face>0).mean()),'text_candidate_fraction':float((text>0).mean()),'protection_mean':float(protect.mean()),'texture_mean':float(texture.mean()),'combined_alpha_mean':float(weights['V3_Combined'].mean())})
        if i%25==0:print('Generate',seq,i+1,'/',len(ef),flush=True)
    write_csv(root/'mask_stats.csv',stats)
    return names

def main():
    MET.mkdir(parents=True,exist_ok=True)
    protocol={'face_detector':'OpenCV Haar frontalface_default, minNeighbors=5','text_detector':'MSER horizontal line candidates; not OCR','texture':'sqrt(Gaussian(highpass(gray)^2))/0.025 clipped to [0,1]','alpha':'0.35*(1-risk)*(1-protection)*texture','sigma_detail':1.5,'development':'000; four-way ablation including existing V2','follow_up':'011/015/020 already inspected previously; frozen combination only','selection':'Combined evaluated regardless of development outcome; no parameter search'}
    (MET/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval()
    summaries=[];roi_rows=[]
    for seq in ['000','011','015','020']:
        names=generate(seq,seq=='000')
        methods={n:indexed_frames(ROOT/seq/n) for n in names}
        methods={'DetailHybridV2':indexed_frames(P/f'results/adaptive_hybrid_detail_v2/REDS_{seq}'),**methods}
        gt=indexed_frames(DATA/f'val_sharp/{seq}');ids=sorted(gt)
        q,qr=evaluate_quality(ids,gt,methods,model,torch.device('cuda'))
        t,tr=evaluate_tlpips(ids,gt,methods,model,torch.device('cuda'))
        flow,fr=evaluate_flow_metrics(ids,gt,methods)
        for n in methods:summaries.append({'sequence':seq,'method':n,**q[n],**t[n],**flow[n]})
        for rows in [qr,tr,fr]:
            for r in rows:r['sequence']=seq
        for filename,rows in [('quality',qr),('tlpips',tr),('flow',fr)]:write_csv(MET/f'{seq}_{filename}.csv',rows)
        # Shared detected regions on EDVR, evaluated against GT for all variants.
        compare={'EDVR':collect_frames(inputs(seq)[0]),'DetailHybridV2':indexed_frames(P/f'results/adaptive_hybrid_detail_v2/REDS_{seq}'),**methods}
        for n,files in compare.items():
            for f in ids:
                a=read_float_bgr(files[f]);b=read_float_bgr(gt[f])
                for region in ['FaceMask','TextCandidateMask']:
                    mask=cv2.imread(str(ROOT/seq/region/f'{f}.png'),0)>127
                    count=int(mask.sum())
                    if count:roi_rows.append({'sequence':seq,'method':n,'frame':f,'region':region,'pixels':count,'squared_error_sum':float(np.sum((a[mask].astype(np.float64)-b[mask])**2))})
        write_csv(MET/'per_sequence.csv',summaries)
        if roi_rows:write_csv(MET/'region_errors.csv',roi_rows)
        print('SCORED',seq,json.dumps([r for r in summaries if r['sequence']==seq]),flush=True)
    generate('wild')
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
