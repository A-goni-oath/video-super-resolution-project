"""Frozen existing methods/ablations on both HPC datasets; no test-set selection."""
import os as _release_os
from pathlib import Path
from functools import lru_cache
import sys,json
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'downloads/opencv_region_runtime'))
import cv2,numpy as np
from adaptive_hybrid import calculate_maps,robust_normalize,warp_previous_alpha
from part1_baselines import reflect_index,apply_unsharp_mask
from lr_consistency_v5 import project
from direction_c_basicvsrpp import RegionDetectors
from tracked_protection_v4 import track

MAIN=('Bicubic','Lanczos','TemporalAverage','TemporalAverage_Unsharp','EDSR','EDSR-L','EDSR-Finetuned-10k','EDVR','TecoGAN','AdaptiveHybrid','DetailHybridV2','V3_Combined','V3_Protection','TrackedProtectionV4','LRConsistencyV5','BasicVSRPP','BPPFixed035','BPPRiskHybrid','BPPRegionHybrid')
@lru_cache(None)
def recipes():
    r={n:{'family':'main'} for n in MAIN}
    r.update({'FixedBlend_020':{'family':'fixed','alpha':.2},'FixedBlend_035':{'family':'fixed','alpha':.35},'V3_Texture':{'family':'region_texture'}})
    for label,weights in json.loads((P/'configs/historical_temporal_recipes.json').read_text()).items():
        r['TW_'+label]={'family':'temporal_weights','weights':weights}
    for sigma in (.5,1.,1.5):
        for amount in (.25,.5,1.):
            if (sigma,amount)==(1.,.5):continue
            r[f'Unsharp_s{sigma:g}_a{amount:g}']={'family':'unsharp','sigma':sigma,'amount':amount}
    for a in (.2,.35,.5):
        for d in (.5,.7,.9):
            if (a,d)==(.35,.7):continue
            r[f'Risk_A{a:g}_D{d:g}']={'family':'risk','alpha':a,'difference':d}
    for kind in ('Simple','Flow'):
        for h in (.3,.5,.7):r[f'{kind}_h{int(h*100):03d}']={'family':'smooth','kind':kind,'history':h}
    for strength in (.25,1.):r[f'BP_{int(strength*100):03d}']={'family':'backprojection','strength':strength}
    return r

@lru_cache(None)
def old_detectors():
    face=cv2.CascadeClassifier(str(P/'downloads/opencv_detectors/haarcascade_frontalface_default.xml'))
    mser=cv2.MSER_create();mser.setMinArea(25);mser.setMaxArea(1800)
    return face,mser
@lru_cache(None)
def region_detector():return RegionDetectors()
def masks(bgr):
    """Original V3 heuristic at arbitrary HR size; 720p behavior is retained."""
    H,W=bgr.shape[:2];gray=cv2.cvtColor(np.rint(bgr*255).astype(np.uint8),cv2.COLOR_BGR2GRAY)
    small=cv2.resize(gray,(640,360));face=np.zeros_like(gray)
    detector,mser=old_detectors()
    boxes=detector.detectMultiScale(cv2.equalizeHist(small),scaleFactor=1.1,minNeighbors=5,minSize=(15,15))
    for x,y,w,h in boxes:
        x,y,w,h=[int(v) for v in (x*W/640,y*H/360,w*W/640,h*H/360)]
        cv2.rectangle(face,(max(0,x-w//6),max(0,y-h//6)),(min(W-1,x+w+w//6),min(H-1,y+h+h//6)),255,-1)
    chars=np.zeros(small.shape,np.uint8)
    _,boxes=mser.detectRegions(small)
    for x,y,w,h in boxes:
        if 5<=h<=35 and 2<=w<=50 and .15<=w/max(h,1)<=2.5:chars[y:y+h,x:x+w]=255
    joined=cv2.morphologyEx(chars,cv2.MORPH_CLOSE,np.ones((3,13),np.uint8));_,_,stats,_=cv2.connectedComponentsWithStats(joined);text=np.zeros_like(chars)
    for x,y,w,h,area in stats[1:]:
        if 18<=w<=240 and 6<=h<=45 and 2.5<=w/max(h,1)<=20 and area/(w*h)>.35:
            if cv2.connectedComponents(chars[y:y+h,x:x+w])[0]-1>=3:text[y:y+h,x:x+w]=255
    text=cv2.resize(text,(W,H),interpolation=cv2.INTER_NEAREST)
    protection=cv2.GaussianBlur(np.maximum(face,text).astype(np.float32)/255,(0,0),3)
    high=gray.astype(np.float32)/255-cv2.GaussianBlur(gray.astype(np.float32)/255,(0,0),1.5)
    texture=np.clip(np.sqrt(np.maximum(cv2.GaussianBlur(high*high,(0,0),3),0))/.025,0,1)
    return protection,texture
def quant(bgr):return np.clip(np.rint(bgr*255),0,255).astype(np.uint8)

class Variants:
    def __init__(self,lr,branches,methods):
        self.lr=lr;self.branches=branches;self.methods=methods;self.config=recipes();self.state={};self.previous_gray=None
        self.cubic=[cv2.resize(im,(im.shape[1]*4,im.shape[0]*4),interpolation=cv2.INTER_CUBIC) for im in lr]
        self.detectors=region_detector() if 'BPPRegionHybrid' in methods else None
    def average(self,i,weights):
        weights=np.asarray(weights,dtype=np.float32)
        acc=np.zeros_like(self.cubic[i],np.float32);radius=len(weights)//2
        for j,w in enumerate(weights):acc+=self.cubic[reflect_index(i+j-radius,len(self.cubic))].astype(np.float32)*w
        return np.clip(np.rint(acc),0,255).astype(np.uint8)
    def frame(self,i):
        default=[.1,.2,.4,.2,.1];avg=self.average(i,default)
        out={'Bicubic':self.cubic[i],'Lanczos':cv2.resize(self.lr[i],(avg.shape[1],avg.shape[0]),interpolation=cv2.INTER_LANCZOS4),'TemporalAverage':avg,'TemporalAverage_Unsharp':apply_unsharp_mask(avg,1.,.5)}
        for n,arrays in self.branches.items():out[n]=arrays[0 if len(arrays)==1 else i]
        e=out['EDVR'][...,::-1].astype(np.float32)/255;t=out['TecoGAN'][...,::-1].astype(np.float32)/255;b=out['BasicVSRPP'][...,::-1].astype(np.float32)/255
        hybrid,_,alpha,_=calculate_maps(e,t,.7,.3,.35,99)
        delta=t-e;detail=delta-cv2.GaussianBlur(delta,(0,0),1.5);v2=quant(np.clip(e+alpha[...,None]*detail,0,1)).astype(np.float32)/255
        values={'AdaptiveHybrid':hybrid,'DetailHybridV2':v2}
        if any(n in self.methods for n in ('V3_Combined','V3_Protection','V3_Texture','TrackedProtectionV4')):
            protect,texture=masks(e)
            values.update({'V3_Combined':e+(alpha*(1-protect)*texture)[...,None]*detail,'V3_Protection':e+(alpha*(1-protect))[...,None]*detail,'V3_Texture':e+(alpha*texture)[...,None]*detail})
            if 'TrackedProtectionV4' in self.methods:
                raw=np.rint(protect*255).astype(np.uint8).astype(np.float32)/255
                small=cv2.resize(raw,(640,360),interpolation=cv2.INTER_AREA);gray=cv2.resize(cv2.cvtColor(np.rint(e*255).astype(np.uint8),cv2.COLOR_BGR2GRAY),(640,360))
                if 'track' not in self.state:tracked=small;age=np.zeros_like(small)
                else:
                    pg,pm,pa=self.state['track'];tracked,age,_=track(pg,gray,pm,pa,small)
                self.state['track']=(gray,tracked,age);mask=np.maximum(raw,cv2.resize(tracked,(e.shape[1],e.shape[0]),interpolation=cv2.INTER_LINEAR))
                values['TrackedProtectionV4']=e+(alpha*(1-mask))[...,None]*detail
        if 'LRConsistencyV5' in self.methods:values['LRConsistencyV5']=project(v2,self.lr[i][...,::-1].astype(np.float32)/255,.5)
        uncertainty,_=robust_normalize(np.mean((b-t)**2,axis=2)/4,99)
        grayb=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY);edge,_=robust_normalize(cv2.magnitude(cv2.Sobel(grayb,cv2.CV_32F,1,0),cv2.Sobel(grayb,cv2.CV_32F,0,1)),99)
        balpha=.35*(1-np.clip(.7*uncertainty+.3*edge,0,1))
        values['BPPFixed035']=.65*b+.35*t;values['BPPRiskHybrid']=(1-balpha[...,None])*b+balpha[...,None]*t
        if self.detectors and 'BPPRegionHybrid' in self.methods:
            _,_,protect,_,_=self.detectors.masks(np.rint(b*255).astype(np.uint8))
            high=grayb-cv2.GaussianBlur(grayb,(0,0),1.5);texture=np.clip(np.sqrt(np.maximum(cv2.GaussianBlur(high*high,(0,0),3),0))/.025,0,1)
            weight=balpha*texture*(1-protect);values['BPPRegionHybrid']=(1-weight[...,None])*b+weight[...,None]*t
        gray=cv2.cvtColor(np.rint(e*255).astype(np.uint8),cv2.COLOR_BGR2GRAY)
        for n in self.methods:
            cfg=self.config[n];family=cfg['family']
            if family=='temporal_weights':out[n]=self.average(i,cfg['weights'])
            elif family=='unsharp':out[n]=apply_unsharp_mask(avg,cfg['sigma'],cfg['amount'])
            elif family=='fixed':values[n]=(1-cfg['alpha'])*e+cfg['alpha']*t
            elif family=='risk':values[n]=calculate_maps(e,t,cfg['difference'],1-cfg['difference'],cfg['alpha'],99)[0]
            elif family=='backprojection':values[n]=project(v2,self.lr[i][...,::-1].astype(np.float32)/255,cfg['strength'])
            elif family=='smooth':
                previous=self.state.get(n)
                if previous is None:smoothed=alpha
                else:
                    if cfg['kind']=='Flow':previous=warp_previous_alpha(previous,self.previous_gray,gray)[0]
                    smoothed=np.clip(cfg['history']*previous+(1-cfg['history'])*alpha,0,.35)
                self.state[n]=smoothed;values[n]=(1-smoothed[...,None])*e+smoothed[...,None]*t
        self.previous_gray=gray
        for n,v in values.items():out[n]=quant(v)[...,::-1].copy()
        return {n:out[n] for n in self.methods}
