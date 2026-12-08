"""Validate the protection-only candidate selected on REDS000."""
import os as _release_os
from semantic_texture_hybrid import *

def main():
    model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval()
    scores=[]
    for seq in ['011','015','020','wild']:
        ep,tp=inputs(seq);ef,tf=collect_frames(ep),collect_frames(tp)
        dest=ROOT/seq/'V3_Protection';dest.mkdir(parents=True,exist_ok=True)
        for f in sorted(ef):
            e,t=read_float_bgr(ef[f]),read_float_bgr(tf[f])
            _,_,a,_=calculate_maps(e,t,.7,.3,.35,99)
            protect=cv2.imread(str(ROOT/seq/'ProtectionMask'/f'{f}.png'),0).astype(np.float32)/255
            residual=t-e;detail=residual-cv2.GaussianBlur(residual,(0,0),1.5)
            save_png(dest/f'{f}.png',np.clip(e+(a*(1-protect))[...,None]*detail,0,1))
        if seq=='wild':continue
        gt=indexed_frames(DATA/f'val_sharp/{seq}');ids=sorted(gt);methods={'V3_Protection':indexed_frames(dest)}
        q,qr=evaluate_quality(ids,gt,methods,model,torch.device('cuda'))
        t,tr=evaluate_tlpips(ids,gt,methods,model,torch.device('cuda'))
        flow,fr=evaluate_flow_metrics(ids,gt,methods)
        scores.append({'sequence':seq,'method':'V3_Protection',**q['V3_Protection'],**t['V3_Protection'],**flow['V3_Protection']})
        for filename,rows in [('quality',qr),('tlpips',tr),('flow',fr)]:write_csv(MET/f'{seq}_protection_{filename}.csv',rows)
        write_csv(MET/'protection_followup.csv',scores)
        print('Protection scored',seq,json.dumps(scores[-1]),flush=True)
    current=[]
    with (MET/'per_sequence.csv').open(encoding='utf-8-sig',newline='') as f:current=list(csv.DictReader(f))
    current=[r for r in current if not(r['method']=='V3_Protection' and r['sequence']!='000')]+scores
    write_csv(MET/'per_sequence.csv',current)
    print('PROTECTION COMPLETE',flush=True)

if __name__=='__main__':main()
