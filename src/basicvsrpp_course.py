"""Official BasicVSR++ checkpoint conversion and bounded-memory inference.

Only module names are converted; all generator tensors are retained verbatim.
Optical-flow pairs are evaluated in batches of eight. Temporal propagation
remains full-sequence within each at-most-100-frame block, as in BasicSR demo.
"""
import os as _release_os
from pathlib import Path
import argparse,hashlib,json,re,time
import cv2,numpy as np,torch
from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus
from adaptive_hybrid import collect_frames,read_float_bgr,save_png

P=Path(__file__).resolve().parents[1]
D=P.parent/'project1_video_sr'
SOURCE=P/'downloads/basicvsrpp/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth'
CONVERTED=P/'downloads/basicvsrpp/BasicVSRPP_REDS4_BasicSR.pth'

class PairBatchedBasicVSRPP(BasicVSRPlusPlus):
    def compute_flow(self,lqs):
        n,t,c,h,w=lqs.shape
        first=lqs[:,:-1].reshape(-1,c,h,w)
        second=lqs[:,1:].reshape(-1,c,h,w)
        def estimate(a,b):
            result=[]
            for start in range(0,len(a),8):
                part=self.spynet(a[start:start+8],b[start:start+8])
                result.append(part.cpu() if self.cpu_cache else part)
            return torch.cat(result).view(n,t-1,2,h,w)
        backward=estimate(first,second)
        forward=backward.flip(1) if self.is_mirror_extended else estimate(second,first)
        return forward,backward

def load_model():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required: do not skip deformable alignment')
    model=PairBatchedBasicVSRPP(mid_channels=64,num_blocks=7,cpu_cache_length=100)
    checkpoint=torch.load(SOURCE,map_location='cpu',weights_only=False)
    params={};mapping=[]
    for original,tensor in checkpoint['state_dict'].items():
        if not original.startswith('generator.'):continue
        name=original[len('generator.'):]
        name=re.sub(r'(spynet.basic_module.\d+.basic_module.)(\d+).conv.',lambda m:m[1]+str(int(m[2])*2)+'.',name)
        name=name.replace('upsample1.upsample_conv.','upconv1.').replace('upsample2.upsample_conv.','upconv2.')
        if name in params:raise ValueError('Duplicate key mapping')
        params[name]=tensor;mapping.append({'source':original,'target':name,'shape':list(tensor.shape)})
    model.load_state_dict(params,strict=True)
    assert model.is_with_alignment and len(model.deform_align)==4
    CONVERTED.parent.mkdir(parents=True,exist_ok=True);torch.save({'params':params},CONVERTED)
    manifest={'official_url':'https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth','source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'converted_sha256':hashlib.sha256(CONVERTED.read_bytes()).hexdigest(),'tensor_count':len(params),'strict_load':True,'deformable_alignment_branches':len(model.deform_align),'mapping':mapping}
    (SOURCE.parent/'conversion_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return model.cuda().eval()

def infer_folder(model,source,dest,limit=None):
    frames=collect_frames(source);ids=sorted(frames)
    if limit:ids=ids[:limit]
    dest.mkdir(parents=True,exist_ok=True);torch.cuda.reset_peak_memory_stats();begin=time.perf_counter();blocks=[]
    for start in range(0,len(ids),100):
        selected=ids[start:start+100]
        arrays=[cv2.cvtColor(read_float_bgr(frames[f]),cv2.COLOR_BGR2RGB) for f in selected]
        x=torch.from_numpy(np.stack(arrays).transpose(0,3,1,2).copy()).unsqueeze(0).cuda()
        model.is_mirror_extended=False
        with torch.inference_mode():y=model(x)
        if not torch.isfinite(y).all():raise ValueError('Non-finite BasicVSR++ output')
        expected=(1,len(selected),3,x.shape[-2]*4,x.shape[-1]*4)
        if tuple(y.shape)!=expected:raise ValueError(f'Unexpected output shape {y.shape}, expected {expected}')
        for i,f in enumerate(selected):save_png(dest/f'{f}.png',y[0,i].permute(1,2,0).cpu().numpy()[...,::-1])
        blocks.append({'start':selected[0],'end':selected[-1],'frames':len(selected)})
        del x,y;torch.cuda.empty_cache()
        print('BasicVSR++',source,'saved',start+len(selected),'/',len(ids),flush=True)
    meta={'input':str(source),'frames':len(ids),'blocks':blocks,'block_size':100,'flow_pair_batch':8,'time_including_read_inference_save':time.perf_counter()-begin,'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'gpu':torch.cuda.get_device_name(),'alignment_enabled':model.is_with_alignment,'input_color':'RGB [0,1]','note':'Block boundaries reset recurrent propagation; REDS100 frames use a single block.'}
    (dest.parent/(dest.name+'_inference.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sequences',nargs='+',default=['000']);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4);model=load_model()
    for seq in args.sequences:
        if seq.startswith('vimeo_'):
            source=P/'results/lr_consistency_v5/vimeo'/seq[len('vimeo_'):]/'LR'
        elif seq=='wild_self':
            source=P/'archives/wild_video_replaced_20261121_1245/project1_video_sr_wild_video/lr_frames/wild_01'
        else:
            source=D/'wild_video/lr_frames/wild_01' if seq=='wild' else D/f'val_sharp_bicubic/{seq}'
        dest=P/'results/basicvsrpp_course'/('smoke000' if args.smoke else seq)
        infer_folder(model,source,dest,limit=5 if args.smoke else None)
if __name__=='__main__':main()
