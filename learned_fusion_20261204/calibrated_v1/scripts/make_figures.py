import os as _release_os
from env import *
import gc,math
import numpy as np,torch,cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from fusion_core import FeatureBuilder,oracle_alpha,blend,uint8
from evaluate import load_nets,predictions

def architecture(folder):
    fig,ax=plt.subplots(figsize=(15,6));ax.set_xlim(0,15);ax.set_ylim(0,6);ax.axis('off')
    boxes=[(0.2,3.5,2.2,1.2,'LR video\nsequence','#e6edf5'),(3,4.4,2.4,1.1,'BasicVSR++\nfrozen reconstruction','#dcebf7'),(3,2.8,2.4,1.1,'TecoGAN\nfrozen generative branch','#f8e9df'),(3,.9,2.4,1.1,'SPyNet from BasicVSR++\nfrozen LR optical flow','#e4efde'),(6.1,2.5,3.0,2.2,'Three-frame fusion context\nRGB + signed difference\nDoG auxiliary features\nflow-aligned neighbors\nvalidity masks','#edf0f3'),(9.8,2.7,2.2,1.7,'Light U-Net\ntrainable alpha gate\nalpha in [0,1]','#e9ddf6'),(12.7,2.7,2.1,1.7,'H = B + alpha (G-B)\nExact alpha=0 fallback\nNo 35% cap','#dcf0e8')]
    boxes=[(x,y,w,h,label.replace('TecoGAN\nfrozen generative branch','TecoGAN (frozen)\nfixed grid registration\n(-1.5,-1.5) HR pixels'),color) for x,y,w,h,label,color in boxes]
    for x,y,w,h,label,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.03',facecolor=color,edgecolor='#43556a',linewidth=1.2));ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
    for start,end in [((2.4,4.1),(3,4.9)),((2.4,4.1),(3,3.35)),((2.4,3.7),(3,1.45)),((5.4,4.9),(6.1,4.1)),((5.4,3.35),(6.1,3.5)),((5.4,1.45),(6.1,2.9)),((9.1,3.55),(9.8,3.55)),((12,3.55),(12.7,3.55))]:ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=14,color='#43556a',linewidth=1.4))
    ax.text(10.8,.9,'Training supervision only: GT MSE + frozen LPIPS +\nGT-referenced motion-compensated residual loss',ha='center',fontsize=11)
    ax.text(7.5,5.8,'Learned temporal blending of frozen video super-resolution branches',ha='center',fontsize=15)
    fig.tight_layout();fig.savefig(folder/'architecture.png',dpi=200);plt.close(fig)
def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);folder=ROOT/'reports/materials/figures';folder.mkdir(parents=True,exist_ok=True);architecture(folder)
    registry=json.loads((ROOT/'models_frozen.json').read_text());nets=load_nets(registry)
    clips=load_manifest()['clips'];selections=[('REDS','000',89,[640,180,1100,640]),('REDS','015',79,[300,180,830,710]),('Vimeo','00001/0266',3,[210,25,410,245]),('Vimeo','00042/0382',3,[230,30,350,235]),('Wild-self','wild_01',60,[460,170,1080,620]),('Wild-stock','wild_01',60,[300,200,1000,700])];manifest=[]
    names=['BasicVSRPP','TecoGAN','Rec_Best','Per_Best','Temporal_Best'];labels=['BasicVSR++','TecoGAN (registered)','Learned reconstruction','Learned perceptual','Learned temporal']
    for group,ident,t,box in selections:
        c=next(c for c in clips if c['group']==group and c['id']==ident)
        while not branch_file(c,'B').exists() or not branch_file(c,'G').exists() or not flow_file(c).exists():write_json(ROOT/'figures_progress.json',{'stage':'waiting_for_qualitative_frozen_outputs','clip':key(c)});time.sleep(5)
        builder=FeatureBuilder(c);features,flow,mask=builder.features(t);images,alphas=predictions(builder,t,features,nets)
        if c['gt']:
            reference=uint8(builder.gt(t).permute(1,2,0).cpu().numpy());reflabel='GT'
        else:
            source=Path(c['lr'][t]);refpath=source.parent.parent.parent/'original_frames/wild_01'/source.name;reference=cv2.imread(str(refpath))[:,:,::-1].copy();reflabel='Reference capture'
        stem=group+'_'+ident.replace('/','_')+f'_{t:08d}';case=folder/stem;case.mkdir(exist_ok=True)
        panels=[reference]+[images[n] for n in names];texts=[reflabel]+labels
        Image.fromarray(reference).save(case/(reflabel+'.png'))
        for n,im in images.items():Image.fromarray(im).save(case/(n+'.png'))
        for crop in (False,True):
            fig,axes=plt.subplots(2,3,figsize=(12,8 if crop else 5.5))
            for ax,im,label in zip(axes.flat,panels,texts):
                if crop:x1,y1,x2,y2=box;im=im[y1:y2,x1:x2]
                ax.imshow(im,interpolation='nearest' if crop else 'antialiased');ax.set_title(label,fontsize=12);ax.axis('off')
            fig.suptitle(group+' '+ident+', frame '+str(t),fontsize=14);fig.tight_layout();fig.savefig(case/('matched_crops.png' if crop else 'full_comparison.png'),dpi=200);plt.close(fig)
        for crop in (False,True):
            fig,axes=plt.subplots(2,2,figsize=(10,8 if crop else 6))
            for ax,im,label in zip(axes.flat,[reference,images['TecoGAN_Raw'],images['BasicVSRPP'],images['TecoGAN']],[reflabel,'TecoGAN native grid','BasicVSR++','TecoGAN registered']):
                if crop:x1,y1,x2,y2=box;im=im[y1:y2,x1:x2]
                ax.imshow(im,interpolation='nearest' if crop else 'antialiased');ax.set_title(label);ax.axis('off')
            fig.suptitle('Fixed registration ablation: '+group+' '+ident);fig.tight_layout();fig.savefig(case/('registration_crops.png' if crop else 'registration_full.png'),dpi=200);plt.close(fig)
        extra='Rec_OracleWarm32' if 'Rec_OracleWarm32' in images else 'TecoGAN'
        for label,ids in [('input_ablation',['BasicVSRPP','Rec_Single','Rec_Aligned','Rec_DoG',extra]),('blend_controls',['BasicVSRPP','Fixed035','Rule035','ConstantValAlpha','Rec_Best'])]:
            fig,axes=plt.subplots(2,3,figsize=(12,8))
            for ax,im,title in zip(axes.flat,[reference]+[images[n] for n in ids],[reflabel]+ids):
                x1,y1,x2,y2=box;ax.imshow(im[y1:y2,x1:x2],interpolation='nearest');ax.set_title(title,fontsize=11);ax.axis('off')
            fig.suptitle(group+' '+ident+': '+label);fig.tight_layout();fig.savefig(case/(label+'_crops.png'),dpi=200);plt.close(fig)
        fig,axes=plt.subplots(1,4,figsize=(15,4));heat=None
        for ax,name in zip(axes[:3],['Rec_Best','Per_Best','Temporal_Best']):
            a=alphas[name][0].cpu().numpy();heat=ax.imshow(a,cmap='turbo',vmin=0,vmax=1);ax.set_title(name+' alpha');ax.axis('off')
            Image.fromarray(np.rint(a*65535).astype(np.uint16)).save(case/(name+'_alpha16.png'))
        axes[3].imshow(mask[0].cpu().numpy(),cmap='gray',vmin=0,vmax=1);axes[3].set_title('Input-flow valid mask');axes[3].axis('off');fig.colorbar(heat,ax=list(axes[:3]),fraction=.025,pad=.02);fig.suptitle('Learned mixture ratios; not uncertainty probabilities');fig.savefig(case/'alpha_maps.png',dpi=180,bbox_inches='tight');plt.close(fig)
        manifest.append({'group':group,'clip':ident,'frame':t,'crop_xyxy':box,'reference':reflabel,'folder':stem,'selection':'predefined representative scenes, not selected by new test scores'})
        print('Figure',stem,flush=True);del builder,features,alphas,images;gc.collect()
    write_json(folder/'selection_manifest.json',manifest)
    from benchmark_fusion import main as benchmark
    benchmark()
    del nets;torch.cuda.empty_cache()
    from evaluate_wild import main as wild_evaluation
    wild_evaluation()
if __name__=='__main__':main()
