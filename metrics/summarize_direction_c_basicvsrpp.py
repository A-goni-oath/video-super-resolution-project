"""Summaries, paired detected-region metrics, routing audit and Vimeo pilot."""
import os as _release_os
from pathlib import Path
import sys,json,csv
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'downloads/opencv_region_runtime'))
import cv2,numpy as np,torch,lpips
from PIL import Image
from basicsr.metrics import calculate_psnr,calculate_ssim
sys.path.insert(0,str(P/'src'))
from direction_c_basicvsrpp import METHODS,inputs,R,M,D
from adaptive_hybrid import collect_frames
from evaluate_adaptive_hybrid_reds000 import write_csv

SEQUENCES=('000','011','015','020')
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def folder(method,seq):return inputs(seq)[0] if method=='BasicVSRPP' else inputs(seq)[1] if method=='TecoGAN' else R/seq/method

def main():
    torch.set_num_threads(4);cv2.setNumThreads(4)
    quality=[];temporal=[];flow=[];seqrows=[]
    for seq in SEQUENCES:
        seqrows+=read(M/f'{seq}_summary.csv')
        for dest,suffix in [(quality,'quality'),(temporal,'tlpips'),(flow,'flow')]:
            for row in read(M/f'{seq}_{suffix}.csv'):dest.append({'sequence':seq,**row})
    fids={r['method']:float(r['fid']) for r in read(M/'fid/fid_summary.csv')}
    fids['TecoGAN']=float(next(r['fid'] for r in read(P/'metrics/fid_results_REDS4/fid_summary.csv') if r['method']=='TecoGAN'))
    overall=[]
    for method in METHODS+('TecoGAN',):
        qs=[r for r in quality if r['method']==method];ts=[r for r in temporal if r['method']==method];fs=[r for r in flow if r['method']==method]
        assert len(qs)==400 and len(ts)==396 and len(fs)==396
        row={'method':method,'frame_count':400,'temporal_pair_count':396}
        for rows,keys in [(qs,['psnr','ssim','lpips']),(ts,['tlpips']),(fs,['gt_twe','warp_mae'])]:
            for key in keys:
                vals=np.array([float(r[key]) for r in rows]);row[key]=float(vals.mean());row[key+'_std']=float(vals.std())
        row['fid']=fids[method];overall.append(row)
    write_csv(M/'overall_400frames.csv',overall);write_csv(M/'per_sequence.csv',seqrows)
    for name,rows in [('per_frame_quality',quality),('per_pair_tlpips',temporal),('per_pair_flow',flow)]:write_csv(M/f'{name}.csv',rows)
    old=read(P/'metrics/lr_consistency_v5/REDS4/all_methods_REDS4_latest.csv')
    old=[r for r in old if r['method'] not in METHODS]
    for row in overall:
        if row['method']=='TecoGAN':continue
        old.append({'method':row['method'],'frame_count':400,'temporal_pair_count':396,**{k:row[k] for k in ['psnr','ssim','lpips','fid','tlpips']},'tlpips_x100':row['tlpips']*100,'gt_twe_supplementary':row['gt_twe'],'warp_mae_supplementary':row['warp_mae']})
    write_csv(M/'all_methods_with_basicvsrpp.csv',old)

    # Common learned-detector masks for all variants; do not treat as GT labels.
    sums={};coverage=[];failures=[];frame_counts=[]
    for seq in SEQUENCES+('wild','wild_self'):
        bfiles=collect_frames(inputs(seq)[0]);methods={n:collect_frames(folder(n,seq)) for n in METHODS[1:]}
        expected=100 if seq in SEQUENCES else 210 if seq=='wild' else 185
        if len(bfiles)!=expected:raise ValueError('Wrong input count')
        for n,files in methods.items():
            if set(files)!=set(bfiles):raise ValueError(f'{seq}/{n}: misaligned frames')
        stats=read(R/seq/'routing_stats.csv')
        coverage.append({'sequence':seq,'frames':len(stats),'frames_with_faces':sum(int(r['face_count'])>0 for r in stats),'frames_with_text':sum(int(r['text_count'])>0 for r in stats),**{k:float(np.mean([float(r[k]) for r in stats])) for k in ['face_fraction','text_fraction','uncertainty_mean','texture_mean','risk_alpha_mean','region_alpha_mean']}})
        for f in sorted(bfiles):
            base=cv2.imread(str(bfiles[f]));ims={'BasicVSRPP':base,**{n:cv2.imread(str(files[f])) for n,files in methods.items()}}
            mask_paths={name:R/seq/name/f'{f}.png' for name in ['FaceMask','TextMask']}
            masks={name:cv2.imread(str(path),0)>127 for name,path in mask_paths.items()}
            core=masks['FaceMask']|masks['TextMask']
            if core.any() and not np.array_equal(ims['BPPRegionHybrid'][core],base[core]):failures.append({'sequence':seq,'frame':f})
            for im in ims.values():
                if im is None or im.shape!=(720,1280,3):raise ValueError(f'Bad image {seq}/{f}')
            if seq in SEQUENCES:
                gt=cv2.imread(str(D/f'val_sharp/{seq}/{f}.png')).astype(np.float64)
                for area,mask in masks.items():
                    count=int(mask.sum())
                    if count:
                        for n,im in ims.items():
                            key=(n,area);item=sums.setdefault(key,[0.,0,0]);item[0]+=float(np.sum((im[mask].astype(np.float64)-gt[mask])**2));item[1]+=count;item[2]+=1
        frame_counts.append({'sequence':seq,'frames_per_variant':len(bfiles),'variants':len(METHODS)})
        print('Audit/region metrics',seq,'passed',flush=True)
    region=[{'method':n,'region':area,'pixel_count':v[1],'covered_frames':v[2],'psnr':float(10*np.log10(255**2/max(v[0]/(3*v[1]),1e-15)))} for (n,area),v in sums.items()]
    write_csv(M/'detected_region_psnr.csv',region);write_csv(M/'detector_coverage.csv',coverage)
    audit={'protected_core_mismatch_frames':failures,'frame_counts':frame_counts,'note':'Hard detected cores preserve exact BasicVSR++ PNG pixels. Detector masks are not human annotations.'}
    (M/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    if failures:raise AssertionError('Protected cores changed')

    # External small pilot: center GT only, no fabricated full temporal score.
    clips=json.loads((P/'metrics/lr_consistency_v5/vimeo_selection.json').read_text())['clips']
    model=lpips.LPIPS(net='alex',version='0.1').cuda().eval();rows=[]
    for clip in clips:
        seq='vimeo_'+clip.replace('/','_');gt=cv2.cvtColor(cv2.imread(str(D/'vimeo90k_test/target'/clip/'im4.png')),cv2.COLOR_BGR2RGB)
        for n in METHODS+('TecoGAN',):
            files=collect_frames(folder(n,seq));assert len(files)==7
            sr=cv2.cvtColor(cv2.imread(str(files['00000003'])),cv2.COLOR_BGR2RGB)
            def tensor(x):return torch.from_numpy(x.copy()).permute(2,0,1).float().unsqueeze(0).cuda()/127.5-1
            with torch.inference_mode():percept=float(model(tensor(sr),tensor(gt)).item())
            rows.append({'clip':clip,'method':n,'psnr':float(calculate_psnr(sr,gt,crop_border=0,test_y_channel=False)),'ssim':float(calculate_ssim(sr,gt,crop_border=0,test_y_channel=False)),'lpips':percept})
    write_csv(M/'vimeo_per_center_frame.csv',rows)
    vs=[{'method':n,'center_frames':12,**{k:float(np.mean([r[k] for r in rows if r['method']==n])) for k in ['psnr','ssim','lpips']}} for n in METHODS+('TecoGAN',)]
    write_csv(M/'vimeo_summary.csv',vs)
    (M/'complete_results.json').write_text(json.dumps({'overall':overall,'detected_region':region,'coverage':coverage,'audit':audit,'vimeo_pilot':vs,'sample_scope':'four course REDS folders and 12 selected Vimeo septuplets; not the entire Vimeo dataset','uncertainty_limit':'uncalibrated two-expert variance; no probability calibration or human uncertainty labels'},indent=2),encoding='utf-8')
    print('Overall',json.dumps(overall),flush=True)
if __name__=='__main__':main()
