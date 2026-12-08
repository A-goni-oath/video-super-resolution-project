import os as _release_os
from env import *
import argparse,time,hashlib
import numpy as np,torch
from patch_features import PatchFeatureBuilder
import cv2
def ready(c):return branch_file(c,'B').exists() and branch_file(c,'G').exists() and flow_file(c).exists()
def wait_for(c):
    while not ready(c):write_json(ROOT/'patch_progress.json',{'stage':'waiting_for_frozen_outputs','clip':key(c)});time.sleep(5)
def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['validation','train']);p.add_argument('--patches-per-frame',type=int,default=2);a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);np.random.seed(2404);torch.manual_seed(2404);patch=128;start=time.time()
    for group in a.groups:
        dest=ROOT/'cache/patches'/group;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'complete.json').exists():continue
        clips=[c for c in load_manifest()['clips'] if c['group']==group];n=sum((c['frames']-3)*a.patches_per_frame for c in clips)
        maps={}
        for name,shape,dtype in [('features',(n,2,29,patch,patch),np.float16),('images',(n,6,3,patch,patch),np.uint8),('flow',(n,2,patch,patch),np.float32),('mask',(n,1,patch,patch),np.uint8)]:
            maps[name]=np.lib.format.open_memmap(dest/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
        index=0;metadata=[];rng=np.random.default_rng(2404 if group=='train' else 9404)
        for c in clips:
            wait_for(c);builder=PatchFeatureBuilder(c)
            for t in range(2,c['frames']-1):
                builder.begin(t);target=builder.gt(t);previous_target=builder.gt(t-1)
                for k in range(a.patches_per_frame):
                    # Multiples of four keep U-Net pooling phase consistent with whole-frame inference.
                    x=int(rng.integers(0,(builder.w-patch)//4+1))*4;y=int(rng.integers(0,(builder.h-patch)//4+1))*4
                    features,flow,mask=builder.features_patch(t,x,y,patch);previous_features,_,_=builder.features_patch(t-1,x,y,patch)
                    raw=torch.stack([a[:,y:y+patch,x:x+patch] for a in (builder.image('B',t),builder.image('G',t),target,builder.image('B',t-1),builder.image('G',t-1),previous_target)])
                    maps['features'][index]=torch.stack((features,previous_features)).cpu().numpy().astype(np.float16)
                    maps['images'][index]=np.rint(raw.cpu().numpy()*255).clip(0,255).astype(np.uint8)
                    maps['flow'][index]=flow.cpu().numpy();maps['mask'][index]=mask.cpu().numpy().astype(np.uint8)
                    metadata.append({'clip':key(c),'frame':t,'x':x,'y':y});index+=1
            for arr in maps.values():arr.flush()
            print('Patches',group,key(c),index,'/',n,flush=True);write_json(ROOT/'patch_progress.json',{'stage':'build_patches','group':group,'clip':key(c),'completed':index,'total':n,'seconds':time.time()-start})
            del builder,previous_features,features,raw,target,previous_target;torch.cuda.empty_cache()
        assert index==n
        write_json(dest/'index.json',metadata);write_json(dest/'complete.json',{'samples':n,'patch_size':patch,'patches_per_center':a.patches_per_frame,'features':'FP16 cached features, converted to FP32 for training; loss RGB is original uint8/255','flow':'FP32 SPyNet LR flow upsampled with displacement x4','contexts':'Each sample provides t and t-1 features, each with its full three-frame context; four raw time indices are used','training_GT_only':group=='train','selection_GT_only':group=='validation','fixed_G_registration':REGISTRATION,'producer':'ROI extraction with full global sampling coordinates and Gaussian support halo16; checked against full-frame features'})
if __name__=='__main__':main()
