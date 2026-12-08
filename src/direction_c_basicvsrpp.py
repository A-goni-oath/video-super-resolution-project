"""Direction C: BasicVSR++ reconstruction, TecoGAN textures and pixel routing.

Uncertainty is a two-expert disagreement variance proxy, not a calibrated
probability. Faces/text are detected with YuNet/PP-OCRv3. No GT enters routing.
"""
import os as _release_os
from pathlib import Path
import sys,argparse,json,hashlib,time
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'downloads/opencv_region_runtime'))
import cv2,numpy as np,torch,lpips
from adaptive_hybrid import collect_frames,read_float_bgr,robust_normalize,save_png
sys.path.insert(0,str(P/'metrics'))
from evaluate_adaptive_hybrid_reds000 import indexed_frames,evaluate_quality,evaluate_tlpips,evaluate_flow_metrics,write_csv
D=P.parent/'project1_video_sr';R=P/'results/direction_c_basicvsrpp';M=P/'metrics/direction_c_basicvsrpp'
METHODS=('BasicVSRPP','BPPFixed035','BPPRiskHybrid','BPPRegionHybrid')

class RegionDetectors:
    def __init__(self):
        folder=P/'downloads/opencv_detectors'
        self.face=cv2.FaceDetectorYN.create(str(folder/'face_detection_yunet_2023mar.onnx'),'',(640,360),.8,.3,5000)
        self.text=cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(str(folder/'text_detection_cn_ppocrv3_2023may.onnx')))
        self.text.setInputSize((960,544));self.text.setInputMean((123.675,116.28,103.53))
        self.text.setInputScale(1/255/np.array([.229,.224,.225]))
        self.text.setBinaryThreshold(.3);self.text.setPolygonThreshold(.5);self.text.setUnclipRatio(2.0);self.text.setMaxCandidates(200)
        M.mkdir(parents=True,exist_ok=True)
        assets=[]
        for filename,url,license_file in [
            ('face_detection_yunet_2023mar.onnx','https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx','YuNet_LICENSE.txt'),
            ('text_detection_cn_ppocrv3_2023may.onnx','https://huggingface.co/opencv/text_detection_ppocr/resolve/main/text_detection_cn_ppocrv3_2023may.onnx','PP_OCR_LICENSE.txt')]:
            assets.append({'file':filename,'url':url,'sha256':hashlib.sha256((folder/filename).read_bytes()).hexdigest(),'license_file':license_file,'license_present':(folder/license_file).is_file()})
        (M/'detector_manifest.json').write_text(json.dumps({'opencv':cv2.__version__,'assets':assets},indent=2),encoding='utf-8')

    def masks(self,bgr):
        h,w=bgr.shape[:2]
        self.face.setInputSize((640,360));_,faces=self.face.detect(cv2.resize(bgr,(640,360)))
        face=np.zeros((h,w),np.uint8);text=np.zeros_like(face)
        boxes=[];polys=[]
        if faces is not None:
            for f in faces:
                x,y,fw,fh=f[:4]*np.array([w/640,h/360,w/640,h/360])
                x1,y1=max(0,int(x-.1*fw)),max(0,int(y-.1*fh));x2,y2=min(w,int(x+1.1*fw)),min(h,int(y+1.1*fh))
                if x2>x1 and y2>y1:
                    cv2.rectangle(face,(x1,y1),(x2-1,y2-1),255,-1);boxes.append([x1,y1,x2,y2,float(f[-1])])
        polygons,conf=self.text.detect(cv2.resize(bgr,(960,544)))
        for poly,score in zip(polygons,conf):
            vertices=np.rint(np.asarray(poly)*np.array([w/960,h/544])).astype(np.int32)
            cv2.fillPoly(text,[vertices],255);polys.append({'vertices':vertices.tolist(),'score':float(score)})
        core=np.maximum(face,text).astype(np.float32)/255
        soft=np.maximum(core,cv2.GaussianBlur(core,(0,0),3))
        return face,text,soft,boxes,polys

def inputs(seq):
    if seq.startswith('vimeo_'):
        te=P/'results/lr_consistency_v5/vimeo'/seq[len('vimeo_'):]/'tecogan/clip'
    elif seq=='wild_self':
        te=P/'archives/wild_video_replaced_20261121_1245/results_wild_video/tecogan/wild_01'
    else:
        te=P/'results/wild_video/tecogan/wild_01' if seq=='wild' else P/f'results/tecogan/REDS_{seq}'
    return P/f'results/basicvsrpp_course/{seq}',te

def generate(seq,detectors):
    bp,tp=inputs(seq);bf,tf=collect_frames(bp),collect_frames(tp)
    if set(bf)!=set(tf):raise ValueError('BasicVSR++ and TecoGAN frame IDs differ')
    dest=R/seq
    for name in METHODS[1:]+('UncertaintyMap','ArtifactRiskMap','FaceMask','TextMask','ProtectionMask','TextureMap','AlphaMap'):(dest/name).mkdir(parents=True,exist_ok=True)
    stats=[];detections=[]
    for i,f in enumerate(sorted(bf)):
        b,g=read_float_bgr(bf[f]),read_float_bgr(tf[f])
        if b.shape!=g.shape:raise ValueError('Branch resolution mismatch')
        # Variance of two model outputs around their ensemble mean.
        variance=np.mean((b-g)**2,axis=2)/4
        uncertainty,scale=robust_normalize(variance,99)
        gray=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
        edge,_=robust_normalize(cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1)),99)
        risk=np.clip(.7*uncertainty+.3*edge,0,1)
        alpha=.35*(1-risk)
        detail=gray-cv2.GaussianBlur(gray,(0,0),1.5)
        texture=np.clip(np.sqrt(np.maximum(cv2.GaussianBlur(detail*detail,(0,0),3),0))/.025,0,1)
        face,text,protect,boxes,polys=detectors.masks(np.rint(b*255).astype(np.uint8))
        route=alpha*texture*(1-protect)
        # Within the hard detected cores, route==0 preserves the exact BPP pixels.
        outputs={'BPPFixed035':.65*b+.35*g,'BPPRiskHybrid':(1-alpha[...,None])*b+alpha[...,None]*g,'BPPRegionHybrid':(1-route[...,None])*b+route[...,None]*g}
        for name,image in outputs.items():save_png(dest/name/f'{f}.png',image)
        for name,image in [('UncertaintyMap',uncertainty),('ArtifactRiskMap',risk),('FaceMask',face/255.),('TextMask',text/255.),('ProtectionMask',protect),('TextureMap',texture),('AlphaMap',route)]:save_png(dest/name/f'{f}.png',image)
        stats.append({'sequence':seq,'frame':f,'face_count':len(boxes),'text_count':len(polys),'face_fraction':float((face>0).mean()),'text_fraction':float((text>0).mean()),'uncertainty_scale':scale,'uncertainty_mean':float(uncertainty.mean()),'texture_mean':float(texture.mean()),'risk_alpha_mean':float(alpha.mean()),'region_alpha_mean':float(route.mean())})
        detections.append({'frame':f,'face_boxes':boxes,'text_polygons':polys})
        if i%25==0:print('Route',seq,i+1,'/',len(bf),flush=True)
    write_csv(dest/'routing_stats.csv',stats)
    (dest/'detections.json').write_text(json.dumps(detections,indent=2),encoding='utf-8')

def method_frames(seq):
    return {'BasicVSRPP':indexed_frames(inputs(seq)[0]),**{n:indexed_frames(R/seq/n) for n in METHODS[1:]},'TecoGAN':indexed_frames(inputs(seq)[1])}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sequences',nargs='+',default=['000']);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(4);M.mkdir(parents=True,exist_ok=True)
    protocol={'methods':METHODS,'alpha_max':.35,'uncertainty':'mean_c((BasicVSRPP-TecoGAN)^2)/4, normalized by frame99 percentile; uncalibrated two-expert variance','artifact_risk':'.7 normalized_variance + .3 normalized_Sobel','texture_gate':'sqrt(Gaussian((gray-Gaussian(gray,sigma1.5))^2))/0.025, clipped','fixed':'0.65 BPP + 0.35 TecoGAN','risk':'alpha=.35*(1-artifact_risk)','region':'alpha_region=alpha*texture_gate*(1-protection)','protected_pixels':'alpha exactly zero in detected face/text cores','face':'YuNet 2023mar, conf0.8','text':'PP-OCRv3 CN text detector 2023may, binary0.3 polygon0.5; detection only, no recognition','GT':'only scoring; no GT in routing or detection','cv2':cv2.__version__,'sequence_protocol':'RGB 1280x720, crop0, AlexNetv0.1, 100frames/99pairs each','chosen_before_full_evaluation':True}
    (M/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    detectors=RegionDetectors();model=None
    for seq in args.sequences:
        generate(seq,detectors)
        if seq not in ('000','011','015','020'):continue
        if model is None:model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval()
        gt=indexed_frames(D/f'val_sharp/{seq}');ids=sorted(gt);methods=method_frames(seq)
        q,qr=evaluate_quality(ids,gt,methods,model,torch.device('cuda'))
        t,tr=evaluate_tlpips(ids,gt,methods,model,torch.device('cuda'))
        fl,fr=evaluate_flow_metrics(ids,gt,methods)
        rows=[{'sequence':seq,'method':n,**q[n],**t[n],**fl[n]} for n in methods]
        for name,data in [('summary',rows),('quality',qr),('tlpips',tr),('flow',fr)]:write_csv(M/f'{seq}_{name}.csv',data)
        print('SCORED',seq,json.dumps(rows),flush=True)
if __name__=='__main__':main()
