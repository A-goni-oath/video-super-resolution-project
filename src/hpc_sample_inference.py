"""Resumable inference of the complete course samples, no training or subsampling."""
import os as _release_os
from pathlib import Path
import sys,json,time,argparse,gc,shutil,re
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'downloads/opencv_region_runtime'))
import cv2,numpy as np,torch
from basicsr.archs.edsr_arch import EDSR
from basicsr.archs.edvr_arch import EDVR
from basicsr.data.data_util import generate_frame_indices
from basicvsrpp_course import load_model
from hpc_tecogan_worker_cache import save_cache
D=Path(_release_os.environ.get('VSR_DATA_ROOT',str(P.parent/'project1_video_sr')));M=P/'metrics/hpc_samples';CACHE=P/'results/hpc_samples/cache'
METHODS=('EDSR','EDSR-L','EDSR-Finetuned-10k','EDVR','BasicVSRPP')
def read(path):
    im=cv2.imread(str(path));assert im is not None,str(path)
    return im[:,:,::-1].copy()
def cache_path(c,method):return CACHE/c['dataset']/method/(c['clip'].replace('/','_')+'.npz')
def legacy(c,method):
    seq=c['clip']
    if c['dataset']=='Vimeo-LR':
        return P/'results/basicvsrpp_course'/('vimeo_'+seq.replace('/','_')) if method=='BasicVSRPP' else None
    if method=='BasicVSRPP':return P/f'results/basicvsrpp_course/{seq}'
    if method=='EDVR':
        run='course_EDVR_REDS1_x4' if seq=='000' else 'course_EDVR_REDS3_x4'
        return P/f'third_party/BasicSR/results/{run}/visualization/REDS4/{seq}'
    variant={'EDSR':'M','EDSR-L':'L','EDSR-Finetuned-10k':'FT'}[method]
    run=f'course_EDSR_Mx4_FT10k_REDS{seq}' if variant=='FT' else f'course_EDSR_{variant}x4_REDS{seq}'
    return P/f'third_party/BasicSR/results/{run}/visualization/REDS{seq}'
def network(method):
    base=P/'third_party/BasicSR'
    if method=='BasicVSRPP':return load_model()
    if method=='EDVR':
        model=EDVR(num_feat=128,num_frame=5,deformable_groups=8,num_extract_block=5,num_reconstruct_block=40,with_tsa=True)
        path=base/'experiments/pretrained_models/EDVR/EDVR_L_x4_SR_REDS_official-9f5f5039.pth';key='params'
    else:
        large=method=='EDSR-L';model=EDSR(3,3,num_feat=256 if large else 64,num_block=32 if large else 16,res_scale=.1 if large else 1)
        if method=='EDSR-Finetuned-10k':path=base/'experiments/course_EDSR_Mx4_REDS_finetune_30k/models/net_g_10000.pth';key='params_ema'
        else:
            file='EDSR_Lx4_f256b32_DIV2K_official-76ee1c8f.pth' if large else 'EDSR_Mx4_f64b16_DIV2K_official-0c287733.pth'
            path=base/'experiments/pretrained_models/EDSR'/file;key='params'
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)[key],strict=True)
    return model.cuda().eval()
def infer(model,method,images,indices):
    x=torch.from_numpy(np.stack(images).transpose(0,3,1,2).copy()).float().cuda()/255
    outputs=[]
    with torch.inference_mode():
        if method=='BasicVSRPP':
            model.is_mirror_extended=False;result=model(x[None])[0]
            outputs=[result[i] for i in indices]
        else:
            for i in indices:
                xx=x[generate_frame_indices(i,len(images),5,'reflection_circle')][None] if method=='EDVR' else x[i:i+1]
                outputs.append(model(xx)[0].cpu())
        arr=np.stack([im.detach().clamp(0,1).permute(1,2,0).cpu().numpy() for im in outputs])
    return np.rint(arr*255).astype(np.uint8)
def main():
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['REDS-sample','Vimeo-LR']);p.add_argument('--methods',nargs='+',default=METHODS);p.add_argument('--limit',type=int);a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2)
    clips=json.loads((M/'dataset_manifest.json').read_text(encoding='utf-8'))['clips'];start=time.time()
    for method in a.methods:
        model=None
        for ds in a.datasets:
            selected=[c for c in clips if c['dataset']==ds]
            if a.limit:selected=selected[:a.limit]
            for j,c in enumerate(selected):
                dest=cache_path(c,method)
                indices=list(range(len(c['lr']))) if method in ('EDVR','BasicVSRPP') or ds=='REDS-sample' else [3]
                if not dest.exists():
                    if shutil.disk_usage(P).free<8*1024**3:raise RuntimeError('Less than 8GiB free; pause instead of exhausting disk')
                    old=legacy(c,method);files=sorted(old.glob('*.png')) if old else []
                    if len(files)==len(c['lr']):
                        output=np.stack([read(files[i]) for i in indices]);origin=str(old)
                    else:
                        if model is None:model=network(method)
                        output=infer(model,method,[read(D/path) for path in c['lr']],indices);origin='strict pretrained network inference'
                    save_cache(dest,output,indices,origin)
                state={'state':'running','stage':'inference','method':method,'dataset':ds,'clip':c['clip'],'completed':j+1,'total':len(selected),'elapsed_seconds':time.time()-start}
                (M/'gpu_progress.json').write_text(json.dumps(state),encoding='utf-8')
                if j%25==0 or ds=='REDS-sample':print(json.dumps(state),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    (M/'gpu_progress.json').write_text(json.dumps({**state,'state':'complete'}),encoding='utf-8')
if __name__=='__main__':main()
