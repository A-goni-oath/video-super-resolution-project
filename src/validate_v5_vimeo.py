"""Fixed, deterministic 12-clip Vimeo center-frame external pilot."""
import os as _release_os
from pathlib import Path
import sys,json,subprocess,hashlib
import cv2,numpy as np,torch,lpips
from adaptive_hybrid import read_float_bgr,save_png,calculate_maps
from lr_consistency_v5 import project
from basicsr.archs.edvr_arch import EDVR
from basicsr.metrics import calculate_psnr,calculate_ssim
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));D=Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'vimeo90k_test'))
R=P/'results/lr_consistency_v5/vimeo';M=P/'metrics/lr_consistency_v5';M.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(P/'metrics'))
from evaluate_adaptive_hybrid_reds000 import write_csv

def main():
    torch.set_num_threads(4)
    clips=[s.strip() for s in (D/'sep_testlist.txt').read_text().splitlines() if s.strip()]
    indices=np.linspace(0,len(clips)-1,12,dtype=int);selected=[clips[i] for i in indices]
    (M/'vimeo_selection.json').write_text(json.dumps({'indices':indices.tolist(),'clips':selected,'strength':.5,'GT':'center frame only','checkpoint_training_overlap':'not audited; this is held out from our tuning, not guaranteed unseen by checkpoint training'},indent=2),encoding='utf-8')
    net=EDVR(num_feat=128,num_frame=5,deformable_groups=8,num_extract_block=5,num_reconstruct_block=40,with_tsa=True).to('cuda').eval()
    ck=P/'third_party/BasicSR/experiments/pretrained_models/EDVR/EDVR_L_x4_SR_REDS_official-9f5f5039.pth'
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['params'],strict=True)
    for clip in selected:
        root=R/clip.replace('/','_');(root/'LR').mkdir(parents=True,exist_ok=True)
        for i in range(7):
            image=read_float_bgr(D/'low_resolution'/clip/f'im{i+1}.png');save_png(root/'LR'/f'{i:08d}.png',image)
        arrays=[cv2.cvtColor(read_float_bgr(D/'low_resolution'/clip/f'im{i}.png'),cv2.COLOR_BGR2RGB) for i in range(2,7)]
        tensor=torch.from_numpy(np.stack(arrays).transpose(0,3,1,2).copy()).unsqueeze(0).to('cuda')
        with torch.inference_mode():out=net(tensor)[0].permute(1,2,0).cpu().numpy()
        save_png(root/'EDVR.png',out[...,::-1])
    del net;torch.cuda.empty_cache()
    python=Path(_release_os.environ['VSR_TECOGAN_PYTHON']);repo=P/'third_party/TecoGAN'
    for clip in selected:
        root=R/clip.replace('/','_');output=root/'tecogan'
        expected=output/'clip/output_00000003.png'
        if not expected.exists():
            cmd=[str(python),str(repo/'main.py'),'--cudaID','-1','--output_dir',str(output),'--summary_dir',str(root/'logs'),'--mode','inference','--input_dir_LR',str(root/'LR'),'--output_pre','clip','--num_resblock','16','--checkpoint',str(repo/'model/TecoGAN'),'--output_ext','png']
            with (root/'inference.log').open('w',encoding='utf-8') as log:subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
        if not expected.exists():raise FileNotFoundError(expected)
        e,t=read_float_bgr(root/'EDVR.png'),read_float_bgr(expected)
        _,_,a,_=calculate_maps(e,t,.7,.3,.35,99)
        residual=t-e;detail=residual-cv2.GaussianBlur(residual,(0,0),1.5)
        base=np.clip(e+a[...,None]*detail,0,1);save_png(root/'V2.png',base)
        # Use the saved baseline (same quantization as REDS experiments).
        save_png(root/'V5.png',project(read_float_bgr(root/'V2.png'),read_float_bgr(D/'low_resolution'/clip/'im4.png'),.5))
        print('Inferred Vimeo',clip,flush=True)
    model=lpips.LPIPS(net='alex',version='0.1').to('cuda').eval();rows=[]
    for clip in selected:
        root=R/clip.replace('/','_');gt=cv2.cvtColor(cv2.imread(str(D/'target'/clip/'im4.png')),cv2.COLOR_BGR2RGB)
        for name,path in [('EDVR',root/'EDVR.png'),('TecoGAN',root/'tecogan/clip/output_00000003.png'),('V2',root/'V2.png'),('V5',root/'V5.png')]:
            sr=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            if sr.shape!=gt.shape:raise ValueError('Shape mismatch')
            def tensor(im):return torch.from_numpy(im.copy()).permute(2,0,1).float().unsqueeze(0).to('cuda')/127.5-1
            with torch.inference_mode():score=float(model(tensor(sr),tensor(gt)).item())
            rows.append({'clip':clip,'method':name,'psnr':float(calculate_psnr(sr,gt,crop_border=0,test_y_channel=False)),'ssim':float(calculate_ssim(sr,gt,crop_border=0,test_y_channel=False)),'lpips':score})
    write_csv(M/'vimeo_per_center_frame.csv',rows)
    summary=[{'method':name,'center_frames':12,**{k:float(np.mean([r[k] for r in rows if r['method']==name])) for k in ['psnr','ssim','lpips']}} for name in ['EDVR','TecoGAN','V2','V5']]
    write_csv(M/'vimeo_summary.csv',summary)
    rng=np.random.default_rng(42);ci=[]
    for key in ['psnr','ssim','lpips']:
        diffs=np.array([next(r[key] for r in rows if r['clip']==c and r['method']=='V5')-next(r[key] for r in rows if r['clip']==c and r['method']=='V2') for c in selected])
        samples=rng.choice(diffs,(10000,12),replace=True).mean(1)
        ci.append({'metric':key,'mean_V5_minus_V2':float(diffs.mean()),'bootstrap95_lower':float(np.percentile(samples,2.5)),'bootstrap95_upper':float(np.percentile(samples,97.5))})
    write_csv(M/'vimeo_paired_bootstrap.csv',ci)
    print(json.dumps({'summary':summary,'paired_changes':ci},indent=2),flush=True)
if __name__=='__main__':main()
