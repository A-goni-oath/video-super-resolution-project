"""Reliability-gated tracking of semantic protection, with bounded history.

Current detections always take precedence. History decays by 0.65/frame,
is capped at three missed observations, and is rejected at occlusions/cuts.
This changes protection masks, not whole-image alpha smoothing.
"""
import os as _release_os
from semantic_texture_hybrid import *

DEST=P/'results/tracked_protection_v4'
REPORT=P/'metrics/tracked_protection_v4'

def flow(a,b):
    return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)

def track(previous_gray,current_gray,previous_mask,previous_age,current_mask):
    # All tracking quantities use the same 640x360 coordinate system.
    h,w=current_gray.shape
    x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    back=flow(current_gray,previous_gray);forward=flow(previous_gray,current_gray)
    mx,my=x+back[...,0],y+back[...,1]
    def warp(im,nearest=False):
        return cv2.remap(im,mx,my,cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    consistency=np.linalg.norm(back+warp(forward),axis=2)
    photo=np.abs(current_gray.astype(np.float32)-warp(previous_gray).astype(np.float32))/255
    inside=(mx>=0)&(my>=0)&(mx<=w-1)&(my<=h-1)
    valid=inside&(consistency<1.5)&(photo<.08)
    # A conservative global cut check; no blending crosses a detected cut.
    hist_a=cv2.calcHist([previous_gray],[0],None,[32],[0,256]);hist_b=cv2.calcHist([current_gray],[0],None,[32],[0,256])
    cv2.normalize(hist_a,hist_a,alpha=1,norm_type=cv2.NORM_L1);cv2.normalize(hist_b,hist_b,alpha=1,norm_type=cv2.NORM_L1)
    cut=cv2.compareHist(hist_a,hist_b,cv2.HISTCMP_BHATTACHARYYA)>.45 or float(valid.mean())<.1
    warped=warp(previous_mask);age=warp(previous_age,True)+1
    inherited=np.where(valid&(age<=3),.65*warped,0).astype(np.float32)
    if cut:inherited.fill(0)
    tracked=np.maximum(current_mask,inherited)
    new_age=np.where(current_mask>=inherited,0,age).astype(np.float32)
    return tracked,new_age,{'valid_fraction':float(valid.mean()),'cut_reset':bool(cut),'mask_motion_mae_raw':float(np.mean(np.abs(current_mask-warped))),'mask_motion_mae_tracked':float(np.mean(np.abs(tracked-warped)))}

def generate(seq):
    ed,te=inputs(seq);ef,tf=collect_frames(ed),collect_frames(te)
    if set(ef)!=set(tf):raise ValueError('Frame IDs differ')
    for sub in ['Frames','ProtectionMask']:(DEST/seq/sub).mkdir(parents=True,exist_ok=True)
    prevgray=prevmask=age=None;stats=[]
    for i,f in enumerate(sorted(ef)):
        e,t=read_float_bgr(ef[f]),read_float_bgr(tf[f])
        raw=cv2.imread(str(ROOT/seq/'ProtectionMask'/f'{f}.png'),0)
        if raw is None:raise FileNotFoundError(f'{seq}/{f}: protection mask missing')
        raw=raw.astype(np.float32)/255
        current=cv2.resize(raw,(640,360),interpolation=cv2.INTER_AREA)
        gray=cv2.resize(cv2.cvtColor(np.rint(e*255).astype(np.uint8),cv2.COLOR_BGR2GRAY),(640,360))
        if prevgray is None:
            tracked=current;age=np.zeros_like(current);diagnostics={'valid_fraction':1.,'cut_reset':False,'mask_motion_mae_raw':0.,'mask_motion_mae_tracked':0.}
        else:tracked,age,diagnostics=track(prevgray,gray,prevmask,age,current)
        # Preserve the original full-resolution current mask without resampling.
        mask=np.maximum(raw,cv2.resize(tracked,(1280,720),interpolation=cv2.INTER_LINEAR))
        _,_,alpha,_=calculate_maps(e,t,.7,.3,.35,99)
        residual=t-e;detail=residual-cv2.GaussianBlur(residual,(0,0),1.5)
        save_png(DEST/seq/'Frames'/f'{f}.png',np.clip(e+(alpha*(1-mask))[...,None]*detail,0,1))
        save_png(DEST/seq/'ProtectionMask'/f'{f}.png',mask)
        stats.append({'sequence':seq,'frame':f,'raw_coverage':float(raw.mean()),'tracked_coverage':float(mask.mean()),**diagnostics})
        prevgray,prevmask=gray,tracked
        if i%25==0:print('Tracking',seq,i+1,'/',len(ef),flush=True)
    write_csv(DEST/seq/'tracking.csv',stats)

def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    protocol={'history_decay':.65,'max_missed_frames':3,'tracking_size':[640,360],'flow':'Farneback forward/backward','reliability':'inside bounds, FB error < 1.5px, photometric error < 0.08','cut':'histogram Bhattacharyya > 0.45 or valid fraction < 0.1','parameters':'fixed before evaluation, no GT for masks','scope':'same exploratory REDS4; no untouched validation claimed','opencv':cv2.__version__}
    (REPORT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval();scores=[]
    for seq in ['000','011','015','020']:
        generate(seq)
        gt=indexed_frames(DATA/f'val_sharp/{seq}');methods={'TrackedProtectionV4':indexed_frames(DEST/seq/'Frames')};ids=sorted(gt)
        q,qr=evaluate_quality(ids,gt,methods,model,torch.device('cuda'))
        t,tr=evaluate_tlpips(ids,gt,methods,model,torch.device('cuda'))
        fl,fr=evaluate_flow_metrics(ids,gt,methods)
        scores.append({'sequence':seq,'method':'TrackedProtectionV4',**q['TrackedProtectionV4'],**t['TrackedProtectionV4'],**fl['TrackedProtectionV4']})
        for name,rows in [('quality',qr),('tlpips',tr),('flow',fr)]:write_csv(REPORT/f'{seq}_{name}.csv',rows)
        write_csv(REPORT/'per_sequence.csv',scores)
        print('SCORED',seq,json.dumps(scores[-1]),flush=True)
    generate('wild');print('COMPLETE',flush=True)

if __name__=='__main__':main()
