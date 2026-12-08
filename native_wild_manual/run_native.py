"""Explicit manual stages. Does not run anything until invoked by the user."""
import os as _release_os
from pathlib import Path
import sys, argparse, hashlib, json, subprocess, shutil, time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
from env import *
FF=Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'))
SOURCE=PROJECT/'downloads/wild_replacement/pexels_3405791_source.mp4'
NAMES=['Bicubic','BasicVSRPP','TecoGAN','Rec_Best','Per_Best','Temporal_Best']

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()

def clip(): return load_manifest()['clips'][0]

def save(name,t,rgb):
    import cv2
    path=ROOT/'results'/name/f'{t:08d}.png';path.parent.mkdir(parents=True,exist_ok=True)
    assert cv2.imwrite(str(path),rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])

def prepare():
    import cv2,numpy as np
    files=sorted((ROOT/'input').glob('*.png'))
    assert len(files)==60,'Expected exactly 60 input PNGs; found '+str(len(files))
    assert [p.name for p in files]==[f'{i:08d}.png' for i in range(60)],'Input numbering must be 00000000..00000059'
    arrays=[cv2.imread(str(p))[:,:,::-1].copy() for p in files]
    assert all(a.shape==(272,480,3) for a in arrays),'Expected native crop 480x272'
    assert (FF.is_file() or shutil.which(str(FF))) and SOURCE.is_file()
    # Decode original with exactly the same crop, no scale/fps filter. Verify all pixels.
    cmd=[str(FF),'-hide_banner','-loglevel','error','-i',str(SOURCE),'-vf',r'select=between(n\,30\,89),crop=480:272:800:840','-fps_mode','passthrough','-frames:v','60','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    raw=subprocess.run(cmd,check=True,stdout=subprocess.PIPE).stdout
    expected=np.frombuffer(raw,np.uint8).reshape(60,272,480,3)
    assert np.array_equal(expected,np.stack(arrays)),'Input differs from original source frames30..89 native crop; do not label it unscaled'
    protocol={'source':str(SOURCE),'source_sha256':digest(SOURCE),'source_resolution':[2560,1440],
        'source_fps':'30000/1001','selected_source_frames_inclusive':[30,89],
        'frames':60,'crop_xywh':[800,840,480,272],'input_resolution':[480,272],
        'output_resolution':[1920,1088],'spatial_downsampling':False,'temporal_resampling':False,
        'all_input_pixels_match_original_crop':True,'input_hashes':[digest(p) for p in files],
        'ground_truth':None,'stock_not_self_recorded':True,
        'interpretation':'Native-pixel crop of compressed online footage, not full-frame or sensor-raw input; qualitative generalization only',
        'BPP_context':'60 continuous frames; CPU feature caching enabled; no temporal splitting',
        'TecoGAN_warmup':[5,4,3,2,1], 'registration':REGISTRATION}
    p=ROOT/'protocol.json'
    if p.exists():
        old=json.loads(p.read_text(encoding='utf-8'))
        assert old['input_hashes']==protocol['input_hashes'],'Input changed: use a new experiment folder'
    write_json(p,protocol)
    c={'group':'Wild-native','id':'stock_native_crop','lr':[str(p) for p in files],
       'gt':[],'gt_indices':[],'frames':60}
    write_json(ROOT/'manifest.json',{'clips':[c]})
    for i,a in enumerate(arrays): save('Bicubic',i,cv2.resize(a,(1920,1088),interpolation=cv2.INTER_CUBIC))
    print('PASS: 60 native input crops verified pixel-for-pixel; Bicubic saved.',flush=True)

def validate_input():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    files=[Path(x) for x in clip()['lr']]
    assert [digest(x) for x in files]==p['input_hashes'],'Input changed after preparation'

def check():
    import torch,torchvision,cv2
    print('Python:',sys.executable,'Torch:',torch.__version__,'OpenCV:',cv2.__version__,flush=True)
    assert torch.cuda.is_available(),'CUDA is unavailable; activate torch310'
    x=torch.zeros(1,1,8,8,device='cuda');off=torch.zeros(1,18,8,8,device='cuda')
    y=torchvision.ops.deform_conv2d(x,off,torch.ones(1,1,3,3,device='cuda'),padding=1,mask=torch.ones(1,9,8,8,device='cuda'))
    assert y.shape==x.shape
    import bpp_cache
    import fusion_core
    print('PASS: CUDA deformable convolution and project architecture imports; GPU:',torch.cuda.get_device_name(),flush=True)

def attach_bpp_trace(net, torch):
    seen=set()
    def hook(label):
        def before(module,args):
            if label not in seen:
                seen.add(label)
                print('BPP first call:',label,'CUDA allocated MiB:',round(torch.cuda.memory_allocated()/1024**2),flush=True)
        return before
    for label,module in [('spatial feature extraction',net.feat_extract),('SPyNet',net.spynet),*[(k,m) for k,m in net.deform_align.items()]]:
        module.register_forward_pre_hook(hook(label))

def bpp_smoke():
    import torch,numpy as np,cv2
    from bpp_cache import load_model,read
    validate_input();torch.set_num_threads(1);cv2.setNumThreads(1)
    net=load_model();net.cpu_cache_length=0;attach_bpp_trace(net,torch)
    frames=[read(p) for p in clip()['lr'][:6]]
    x=torch.from_numpy(np.stack(frames).transpose(0,3,1,2).copy()).cuda().float()[None]/255
    print('SMOKE: 6 frames at480x272, CPU feature caching ON; existing results untouched.',flush=True)
    # no_grad retains normal tensor bookkeeping on the CPU-cache path.
    with torch.no_grad(): y=net(x)
    torch.cuda.synchronize()
    assert tuple(y.shape)==(1,6,3,1088,1920) and torch.isfinite(y).all()
    from disk_features import enable_disk_features
    print('SMOKE: repeat same6 frames using FP32 disk-backed propagation; compare outputs.',flush=True)
    enable_disk_features(net,ROOT/'cache/bpp_disk_smoke')
    with torch.no_grad(): candidate=net(x)
    torch.cuda.synchronize()
    assert torch.isfinite(candidate).all()
    error=float((y-candidate).abs().max())
    assert error<=1e-6,'Disk cache output differs from original CPU-cache path: '+str(error)
    write_json(ROOT/'bpp_smoke_passed.json',{'frames':6,'shape':list(y.shape),'cpu_cache':True,'torch':torch.__version__,'peak_GPU_MiB':torch.cuda.max_memory_allocated()/1024**2,'gradient_context':'no_grad','video_outputs_written':False,'disk_cache_verified':True,'max_absolute_difference':error,'disk_cache_source_sha256':digest(ROOT/'scripts/disk_features.py')})
    print('PASS: real-size6-frame disk cache equivalence; maximum difference:',error,flush=True)

def bpp():
    import torch,cv2,numpy as np
    from bpp_cache import load_model,read
    validate_input();c=clip();dest=branch_file(c,'B');fp=flow_file(c)
    assert (ROOT/'bpp_smoke_passed.json').is_file(),'Run bpp-smoke and confirm PASS before full60 frames'
    smoke=json.loads((ROOT/'bpp_smoke_passed.json').read_text(encoding='utf-8'))
    assert smoke.get('disk_cache_verified') and smoke.get('disk_cache_source_sha256')==digest(ROOT/'scripts/disk_features.py'),'Re-run bpp-smoke to verify the updated file-backed cache first'
    torch.set_num_threads(1);cv2.setNumThreads(1)
    if dest.exists() and fp.exists(): print('BasicVSR++ cache already complete; skipping.'); return
    net=load_model();attach_bpp_trace(net,torch);lr=[read(p) for p in c['lr']];h,w=lr[0].shape[:2]
    from disk_features import enable_disk_features
    enable_disk_features(net,ROOT/'cache/bpp_disk_full60')
    x=torch.from_numpy(np.stack(lr).transpose(0,3,1,2).copy()).cuda().float()[None]/255
    start=time.time();print('BasicVSR++: full60-frame context, file-backed FP32 propagation cache (~8GB disk). No temporal splitting.',flush=True)
    if not dest.exists():
        net.is_mirror_extended=False
        with torch.no_grad(): y=net(x)
        assert tuple(y.shape)==(1,60,3,h*4,w*4) and torch.isfinite(y).all()
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.stem+'.partial.npy')
        out=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(60,h*4,w*4,3))
        for t in range(60):
            im=np.rint(y[0,t].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
            out[t]=im;save('BasicVSRPP',t,im)
        out.flush();del out,y;tmp.replace(dest);torch.cuda.empty_cache()
    if not fp.exists():
        forward=[];back=[]
        with torch.no_grad():
            for t in range(59):
                forward.append(net.spynet(x[:,t],x[:,t+1])[0].cpu().numpy())
                back.append(net.spynet(x[:,t+1],x[:,t])[0].cpu().numpy())
        fp.parent.mkdir(parents=True,exist_ok=True);tmp=fp.with_suffix('.partial')
        with tmp.open('wb') as f: np.savez_compressed(f,forward=np.stack(forward),backward=np.stack(back))
        tmp.replace(fp)
    write_json(ROOT/'bpp_complete.json',{'frames':60,'full_sequence_context':True,'cpu_cache_length':20,'propagation_cache':'file-backed FP32, no quantization','disk_cache_source_sha256':digest(ROOT/'scripts/disk_features.py'),'six_frame_cache_equivalence':smoke['max_absolute_difference'],'seconds':time.time()-start,'weights':str(ORIGINAL/'assets/basicvsr_plusplus_reds4.pth')})
    print('BasicVSR++ and SPyNet complete.',flush=True)

def teco():
    validate_input()
    from teco_cache import Engine,read
    import numpy as np
    c=clip();path=branch_file(c,'G')
    if path.exists(): print('TecoGAN raw cache already complete; skipping.');return
    lr=[read(p) for p in c['lr']];h,w=lr[0].shape[:2]
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.stem+'.partial.npy')
    out=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(60,h*4,w*4,3))
    start=time.time();engine=Engine(h,w,4);engine.session.run(engine.reset)
    for i,image in enumerate(lr[5:0:-1]+lr):
        feed={engine.x:(image.astype(np.float32)/255)[None]}
        if i:engine.session.run(engine.before,feed_dict=feed)
        result=engine.session.run(engine.output,feed_dict=feed)
        if i>=5:
            t=i-5;out[t]=np.clip(result[0]*255,0,255).astype(np.uint8);save('TecoGAN_Raw',t,out[t])
            if t%10==0: print('TecoGAN CPU:',t+1,'/60',flush=True)
    engine.session.close();out.flush();del out;tmp.replace(path)
    write_json(ROOT/'teco_complete.json',{'frames':60,'device':'CPU','seconds':time.time()-start,'warmup':[5,4,3,2,1]})
    print('TecoGAN raw inference complete; registration is applied during fusion.',flush=True)

def fusion():
    import torch,numpy as np
    from fusion_core import FusionNet,FeatureBuilder,blend,uint8
    validate_input();c=clip()
    assert branch_file(c,'B').exists() and branch_file(c,'G').exists() and flow_file(c).exists(),'Run bpp and teco first'
    registry=json.loads((FORMAL/'models_frozen.json').read_text(encoding='utf-8'));nets={};used={}
    for name in ['Rec_Best','Per_Best','Temporal_Best']:
        item=registry[name];path=Path(item['path']);path=path if path.is_absolute() else PROJECT/path;assert digest(path)==item['sha256'],name+' checkpoint checksum mismatch'
        data=torch.load(path,map_location='cpu',weights_only=False)
        assert data.get('fixed_G_registration')==REGISTRATION
        net=FusionNet(data['mode'],data['width']).cuda().eval().requires_grad_(False)
        net.load_state_dict(data['params'],strict=True);nets[name]=net;used[name]=item
    builder=FeatureBuilder(c);torch.set_num_threads(4)
    with torch.inference_mode():
        for t in range(c['frames']):
            features,_,_=builder.features(t);b=builder.image('B',t);g=builder.image('G',t)
            save('BasicVSRPP',t,uint8(b.permute(1,2,0).cpu().numpy()))
            save('TecoGAN',t,uint8(g.permute(1,2,0).cpu().numpy()))
            for name,net in nets.items():
                a=net(features[None])[0];im=blend(b,g,a)
                save(name,t,uint8(im.permute(1,2,0).cpu().numpy()))
            if t%10==0:print('Frozen learned fusion:',t+1,'/60',flush=True)
    write_json(ROOT/'fusion_complete.json',{'frames':60,'models':used,'registration':REGISTRATION,'new_training':False,'GT_used':False})
    print('All reconstruction/perceptual/temporal fusion outputs saved.',flush=True)

def videos():
    import cv2,numpy as np
    from PIL import Image,ImageDraw,ImageFont
    validate_input();n=clip()['frames'];labels=['Bicubic','BasicVSR++','TecoGAN (registered)','Fusion: reconstruction','Fusion: perceptual','Fusion: temporal']
    for name in NAMES+['TecoGAN_Raw']:
        files=sorted((ROOT/'results'/name).glob('*.png'))
        assert len(files)==n,name+': missing PNGs'
        assert [p.name for p in files]==[f'{t:08d}.png' for t in range(n)]
        for p in files:
            with Image.open(p) as im: assert im.size==(1920,1088),(name,p.name,im.size)
        subprocess.run([str(FF),'-hide_banner','-loglevel','error','-y','-framerate','30000/1001','-start_number','0','-i',str(ROOT/'results'/name/'%08d.png'),'-frames:v',str(n),'-an','-c:v','libx264','-threads','2','-preset','medium','-crf','16','-pix_fmt','yuv420p',str(ROOT/'videos'/(name+'.mp4'))],check=True)
    fontsource=Path('C:/Windows/Fonts/arial.ttf');shutil.copy2(fontsource,ROOT/'runtime/arial.ttf')
    filters=[]
    for i,label in enumerate(labels):
        # Text files avoid filter-language escaping for colons in labels.
        (ROOT/'runtime'/f'label_{i}.txt').write_text(label,encoding='utf-8')
        filters.append(f"[{i}:v]scale=640:362:flags=lanczos,pad=640:400:0:38:black,setsar=1,drawtext=fontfile=runtime/arial.ttf:textfile=runtime/label_{i}.txt:expansion=none:x=12:y=8:fontsize=22:fontcolor=white[v{i}]")
    filters.append(''.join(f'[v{i}]' for i in range(6))+'xstack=inputs=6:layout=0_0|640_0|1280_0|0_400|640_400|1280_400:shortest=1[out]')
    cmd=[str(FF),'-hide_banner','-loglevel','error','-y']
    for name in NAMES:cmd+=['-i',str(ROOT/'videos'/(name+'.mp4'))]
    cmd+=['-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','2','-crf','16','-pix_fmt','yuv420p',str(ROOT/'videos/comparison_native.mp4')]
    subprocess.run(cmd,check=True,cwd=str(ROOT))
    subprocess.run([str(FF),'-hide_banner','-loglevel','error','-y','-framerate','30000/1001','-i',str(ROOT/'input/%08d.png'),'-c:v','libx264','-crf','16','-pix_fmt','yuv420p',str(ROOT/'videos/native_input.mp4')],check=True)
    # Predetermined local frame30 (= original source frame60), before outputs.
    font=ImageFont.truetype(str(fontsource),28);canvas=Image.new('RGB',(1920,800),'white');d=ImageDraw.Draw(canvas)
    for i,(name,label) in enumerate(zip(NAMES,labels)):
        im=Image.open(ROOT/'results'/name/'00000030.png').convert('RGB').resize((640,362),Image.Resampling.LANCZOS)
        x=(i%3)*640;y=(i//3)*400;canvas.paste(im,(x,y+38));d.text((x+12,y+4),label,font=font,fill='black')
    canvas.save(ROOT/'figures/native_comparison_frame30.png')
    sourcecmd=[str(FF),'-hide_banner','-loglevel','error','-y','-i',str(SOURCE),'-vf',r'select=eq(n\,60)','-frames:v','1',str(ROOT/'figures/source_frame60.png')]
    subprocess.run(sourcecmd,check=True)
    im=Image.open(ROOT/'figures/source_frame60.png').convert('RGB');d=ImageDraw.Draw(im);d.rectangle((800,840,1279,1111),outline='red',width=6);d.text((800,800),'Native pixel crop: 480 x 272',font=font,fill='red');im.save(ROOT/'figures/crop_location.png')
    write_json(ROOT/'delivery_complete.json',{'frames_per_method':n,'methods':NAMES,'output_size':[1920,1088],'native_input':'videos/native_input.mp4','comparison':'videos/comparison_native.mp4','figure':'figures/native_comparison_frame30.png','GT_metrics':'not available for native input','new_scores_must_not_replace_old_synthetic_Warp_MAE':True})
    print('Videos, figure, crop-location image and output verification complete.',flush=True)

if __name__=='__main__':
    import faulthandler
    faulthandler.enable(all_threads=True)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','check','bpp-smoke','bpp','teco','fusion','videos']);a=p.parse_args()
    globals()[a.stage.replace('-','_')]()
