import os as _release_os
from env import *
import argparse,hashlib,re,time
import cv2,numpy as np,torch
from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus
class BoundedBPP(BasicVSRPlusPlus):
    def compute_flow(self,lqs):
        n,t,c,h,w=lqs.shape;a=lqs[:,:-1].reshape(-1,c,h,w);b=lqs[:,1:].reshape(-1,c,h,w)
        def calc(x,y):
            parts=[]
            for i in range(0,len(x),1):
                f=self.spynet(x[i:i+1],y[i:i+1]);parts.append(f.cpu() if self.cpu_cache else f)
            return torch.cat(parts).reshape(n,t-1,2,h,w)
        back=calc(a,b);forward=back.flip(1) if self.is_mirror_extended else calc(b,a)
        return forward,back
def load_model():
    path=ORIGINAL/'assets/basicvsr_plusplus_reds4.pth';assert hashlib.sha256(path.read_bytes()).hexdigest()=='db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549'
    net=BoundedBPP(mid_channels=64,num_blocks=7,cpu_cache_length=20);state=torch.load(path,map_location='cpu',weights_only=False)['state_dict'];params={}
    for k,v in state.items():
        if not k.startswith('generator.'):continue
        name=k[10:];name=re.sub(r'(spynet.basic_module.\d+.basic_module.)(\d+).conv.',lambda m:m[1]+str(int(m[2])*2)+'.',name)
        name=name.replace('upsample1.upsample_conv.','upconv1.').replace('upsample2.upsample_conv.','upconv2.');params[name]=v
    net.load_state_dict(params,strict=True);assert len(params)==274 and len(net.deform_align)==4 and net.is_with_alignment
    net=net.cuda().eval();net.requires_grad_(False)
    write_json(ROOT/'assets/bpp_conversion.json',{'strict_load':True,'tensor_count':len(params),'CUDA_alignment_branches':4,'only_names_converted':True})
    return net
def read(path):
    im=cv2.imread(str(DATA/path));assert im is not None,str(path);return im[:,:,::-1].copy()
def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['validation','train','REDS','Vimeo','Wild-self','Wild-stock']);p.add_argument('--limit',type=int);a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);net=load_model();clips=[c for c in load_manifest()['clips'] if c['group'] in a.groups]
    if a.limit:clips=clips[:a.limit]
    start=time.time()
    for i,c in enumerate(clips):
        dest=branch_file(c,'B');flowpath=flow_file(c);dest.parent.mkdir(parents=True,exist_ok=True);flowpath.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or not flowpath.exists():
            lr=[read(f) for f in c['lr']];h,w=lr[0].shape[:2]
            if not dest.exists():
                tmp=dest.with_name(dest.stem+'.partial.npy');out=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(lr),h*4,w*4,3))
                for j in range(0,len(lr),100):
                    selected=lr[j:j+100];x=torch.from_numpy(np.stack(selected).transpose(0,3,1,2).copy()).cuda().float()[None]/255;net.is_mirror_extended=False
                    with torch.inference_mode():y=net(x)
                    assert torch.isfinite(y).all()
                    for k in range(len(selected)):out[j+k]=np.rint(y[0,k].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                    del x,y;torch.cuda.empty_cache()
                out.flush();del out;tmp.replace(dest)
            if not flowpath.exists():
                x=torch.from_numpy(np.stack(lr).transpose(0,3,1,2).copy()).cuda().float()/255;forward=[];backward=[]
                with torch.inference_mode():
                    for j in range(0,len(x)-1,8):
                        forward.append(net.spynet(x[j:j+8 if j+8<len(x) else len(x)-1],x[j+1:min(j+9,len(x))]).cpu().numpy())
                        backward.append(net.spynet(x[j+1:min(j+9,len(x))],x[j:min(j+8,len(x)-1)]).cpu().numpy())
                # forward[t] maps t -> t+1; backward[t] maps t+1 -> t.
                tmp=flowpath.with_suffix('.partial')
                with tmp.open('wb') as f:np.savez_compressed(f,forward=np.concatenate(forward),backward=np.concatenate(backward))
                tmp.replace(flowpath);del x
        state={'stage':'bpp_cache','clip':key(c),'completed':i+1,'total':len(clips),'seconds':time.time()-start};write_json(ROOT/'bpp_progress.json',state)
        if i%25==0 or c['group']!='Vimeo':print(json.dumps(state),flush=True)
if __name__=='__main__':main()
