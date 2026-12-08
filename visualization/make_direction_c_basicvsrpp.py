"""Figures and processed videos for the BasicVSR++ Direction C experiment."""
import os as _release_os
from pathlib import Path
import json,subprocess,zipfile
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];D=P.parent/'project1_video_sr'
R=P/'results/direction_c_basicvsrpp';FIG=P/'visualization/direction_c_basicvsrpp';VD=P/'videos/direction_c_basicvsrpp'
FF=Path(_release_os.environ.get('VSR_FFMPEG','ffmpeg'))
FP=FF.with_name('ffprobe.exe')
METHODS=('BasicVSRPP','BPPFixed035','BPPRiskHybrid','BPPRegionHybrid')
def folder(method,seq):return P/f'results/basicvsrpp_course/{seq}' if method=='BasicVSRPP' else R/seq/method
def rgb(path):
    im=cv2.imread(str(path))
    if im is None:raise FileNotFoundError(path)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
def figure_comparisons():
    FIG.mkdir(parents=True,exist_ok=True)
    selections=[('000',89,(640,180,1100,640)),('011',46,(650,140,1180,670)),('015',79,(300,180,830,710)),('020',93,(650,140,1180,670))]
    labels=['GT','BasicVSR++','TecoGAN','Fixed 35%','Risk hybrid','Protected texture hybrid']
    for crop,stem in [(False,'full_comparison'),(True,'matched_crop_comparison')]:
        fig,axes=plt.subplots(6,4,figsize=(18,19 if crop else 15))
        for col,(seq,i,box) in enumerate(selections):
            f=f'{i:08d}.png';paths=[D/f'val_sharp/{seq}'/f,folder(METHODS[0],seq)/f,P/f'results/tecogan/REDS_{seq}'/f'output_{i:08d}.png',*[folder(n,seq)/f for n in METHODS[1:]]]
            for row,path in enumerate(paths):
                im=rgb(path)
                if crop:x1,y1,x2,y2=box;im=im[y1:y2,x1:x2]
                ax=axes[row,col];ax.imshow(im);ax.set_xticks([]);ax.set_yticks([])
                if col==0:ax.set_ylabel(labels[row],rotation=0,ha='right',va='center',labelpad=12)
                if row==0:ax.set_title(f'REDS {seq}, frame {i}')
        fig.subplots_adjust(left=.15,right=.995,top=.97,bottom=.01,wspace=.025,hspace=.06)
        fig.savefig(FIG/f'{stem}.png',dpi=180,bbox_inches='tight');plt.close(fig)
    seq='000';i=89;f=f'{i:08d}.png'
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    base=rgb(folder('BasicVSRPP',seq)/f);det=json.loads((R/seq/'detections.json').read_text())[i]
    overlay=base.copy()
    for x1,y1,x2,y2,score in det['face_boxes']:cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,255,0),2)
    for poly in det['text_polygons']:cv2.polylines(overlay,[np.asarray(poly['vertices'],np.int32)],True,(255,180,0),2)
    views=[('BasicVSR++',base),('Face/text detections',overlay),('Two-expert uncertainty proxy',cv2.imread(str(R/seq/'UncertaintyMap'/f),0)),('Artifact-risk gate',cv2.imread(str(R/seq/'ArtifactRiskMap'/f),0)),('Protected core + feather',cv2.imread(str(R/seq/'ProtectionMask'/f),0)),('Texture demand',cv2.imread(str(R/seq/'TextureMap'/f),0)),('TecoGAN routing weight (max 0.35)',cv2.imread(str(R/seq/'AlphaMap'/f),0)),('Region hybrid',rgb(folder('BPPRegionHybrid',seq)/f))]
    for ax,(label,im) in zip(axes.flat,views):
        if im.ndim==2:
            upper=.35 if 'routing weight' in label else 1
            heat=ax.imshow(im/255,cmap='turbo',vmin=0,vmax=upper)
            fig.colorbar(heat,ax=ax,fraction=.026,pad=.02)
        else:ax.imshow(im)
        ax.set_title(label,fontsize=10);ax.axis('off')
    fig.tight_layout();fig.savefig(FIG/'pixel_routing_maps.png',dpi=160);plt.close(fig)
    (FIG/'selection_manifest.json').write_text(json.dumps({'selections':selections,'selection_note':'Existing representative scene coordinates, not randomly sampled; static crops do not measure flicker.'},indent=2),encoding='utf-8')

def encode(source,dest,count):
    dest.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([str(FF),'-hide_banner','-loglevel','error','-y','-framerate','30','-i',str(source/'%08d.png'),'-frames:v',str(count),'-an','-c:v','libx264','-preset','medium','-crf','12','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
def comparison(inputs,labels,dest):
    cmd=[str(FF),'-hide_banner','-loglevel','error','-y']
    for file in inputs:cmd+=['-i',str(file)]
    filters=[]
    for i,label in enumerate(labels):filters.append(f"[{i}:v]scale=640:360,drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='{label}':expansion=none:x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.65[v{i}]")
    filters.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|640_0|0_360|640_360[out]')
    cmd+=['-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(dest)];subprocess.run(cmd,check=True)

def main():
    figure_comparisons();VD.mkdir(parents=True,exist_ok=True)
    clips=json.loads((P/'metrics/lr_consistency_v5/vimeo_selection.json').read_text())['clips']
    sequences=['000','011','015','020','wild','wild_self']+['vimeo_'+c.replace('/','_') for c in clips]
    manifest=[]
    def verify(file,seq,method,count,width,height):
        probe=json.loads(subprocess.check_output([str(FP),'-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate','-of','json',str(file)],text=True))['streams'][0]
        if (int(probe['nb_frames']),probe['width'],probe['height'])!=(count,width,height):raise ValueError(f'Encoded video mismatch: {file}, {probe}')
        manifest.append({'sequence':seq,'method':method,'file':str(file.relative_to(P)),'frames':count,'probe':probe,'fps_note':'30fps presentation rate; original REDS/Vimeo sampling rate not established'})
    for seq in sequences:
        count=100 if seq.isdigit() else 185 if seq=='wild_self' else 210 if seq=='wild' else 7
        target=VD/seq
        for n in METHODS:
            file=target/f'{n}.mp4';encode(folder(n,seq),file,count)
            h,w=rgb(folder(n,seq)/'00000000.png').shape[:2]
            verify(file,seq,n,count,w,h)
        comparison([target/f'{n}.mp4' for n in METHODS],['BasicVSR++','Fixed 35%','Risk hybrid','Protected hybrid'],target/'comparison.mp4')
        verify(target/'comparison.mp4',seq,'comparison',count,1280,720)
        if seq in ('wild','wild_self'):
            for name in ['UncertaintyMap','ProtectionMask','AlphaMap']:
                encode(R/seq/name,target/f'{name}.mp4',count)
                verify(target/f'{name}.mp4',seq,name,count,1280,720)
        print('Encoded and verified',seq,flush=True)
    (VD/'video_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Self-recorded outputs are present independently of the stock supplement.
    archive=P/'direction_c_processed_videos_20261123.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        for file in VD.rglob('*'):
            if file.is_file():z.write(file,arcname=str(file.relative_to(P)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('Video package',archive,archive.stat().st_size,flush=True)
if __name__=='__main__':main()
