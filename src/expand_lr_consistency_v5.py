"""Frozen lambda=0.5 V5 on REDS4 and wild, with matching project metrics."""
import os as _release_os
from lr_consistency_v5 import *

OUT=M/'REDS4'

def generate(base,low,dest):
    dest.mkdir(parents=True,exist_ok=True)
    from adaptive_hybrid import collect_frames
    bf,lf=collect_frames(base),collect_frames(low)
    if set(bf)!=set(lf):raise ValueError(f'Frame IDs mismatch: {base}, {low}')
    rows=[]
    for i,f in enumerate(sorted(bf)):
        b,l=read_float_bgr(bf[f]),read_float_bgr(lf[f])
        out=project(b,l,.5);save_png(dest/f'{f}.png',out)
        saved=read_float_bgr(dest/f'{f}.png')
        rows.append({'frame':f,'before_lr_mae':float(np.mean(np.abs(imresize(b,.25)-l))),'after_lr_mae':float(np.mean(np.abs(imresize(saved,.25)-l)))})
        if i%25==0:print('Generate',dest.parent.name,i+1,'/',len(bf),flush=True)
    return rows

def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'strength':.5,'steps':1,'downsample':'BasicSR MATLAB-style antialiased bicubic x0.25','upsample':'same bicubic x4','temporal_smoothing':False,'input':'quantized saved V2 images and provided LR; no GT for correction','wild_limit':'synthetic LR from stock footage; bicubic degradation is approximate for the Lanczos-generated wild input','validation_note':'all REDS4 sequences previously inspected; fixed-setting exploratory evaluation'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval()
    perseq=[];aq=[];at=[];af=[];ar=[]
    for seq in ['000','011','015','020']:
        dest=R/f'REDS_{seq}/BP_050'
        residual=generate(P/f'results/adaptive_hybrid_detail_v2/REDS_{seq}',D/f'val_sharp_bicubic/{seq}',dest)
        gt=indexed_frames(D/f'val_sharp/{seq}');ids=sorted(gt);methods={'LRConsistencyV5':indexed_frames(dest)}
        q,qr=evaluate_quality(ids,gt,methods,model,torch.device('cuda'))
        t,tr=evaluate_tlpips(ids,gt,methods,model,torch.device('cuda'))
        fl,fr=evaluate_flow_metrics(ids,gt,methods)
        perseq.append({'sequence':seq,'method':'LRConsistencyV5',**q['LRConsistencyV5'],**t['LRConsistencyV5'],**fl['LRConsistencyV5']})
        for rows in [qr,tr,fr,residual]:
            for row in rows:row['sequence']=seq
        aq+=qr;at+=tr;af+=fr;ar+=residual
        write_csv(OUT/'per_sequence.csv',perseq)
        print('SCORED',seq,json.dumps(perseq[-1]),flush=True)
    for name,rows in [('per_frame_quality',aq),('per_pair_tlpips',at),('per_pair_flow',af),('per_frame_lr_residual',ar)]:write_csv(OUT/f'{name}.csv',rows)
    summary={'method':'LRConsistencyV5','frame_count':len(aq),'temporal_pair_count':len(at)}
    for rows,keys in [(aq,['psnr','ssim','lpips']),(at,['tlpips']),(af,['gt_twe','warp_mae'])]:
        for key in keys:summary[key]=float(np.mean([row[key] for row in rows]))
    write_csv(OUT/'summary_without_fid.csv',[summary])
    wildres=generate(P/'results/wild_video/detail_hybrid_v2/wild_01',D/'wild_video/lr_frames/wild_01',R/'wild/Frames')
    write_csv(OUT/'wild_lr_residual.csv',wildres)
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':main()
