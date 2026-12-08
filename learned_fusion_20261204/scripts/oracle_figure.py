import os as _release_os
from env import *
import torch,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fusion_core import FeatureBuilder,oracle_alpha,blend,uint8
def main():
    torch.set_num_threads(4);c=next(c for c in load_manifest()['clips'] if c['group']=='validation');builder=FeatureBuilder(c);t=60;b=builder.image('B',t);g=builder.image('G',t);y=builder.gt(t);a=oracle_alpha(b,g,y);h=blend(b,g,a)
    folder=ROOT/'reports/materials/figures';folder.mkdir(parents=True,exist_ok=True);fig,axes=plt.subplots(2,3,figsize=(12,6.5))
    for ax,label,x in zip(axes.flat[:4],['GT','BasicVSR++','TecoGAN','GT-dependent oracle'],[y,b,g,h]):ax.imshow(uint8(x.permute(1,2,0).cpu().numpy()));ax.set_title(label);ax.axis('off')
    p=axes.flat[4].imshow(a[0].cpu().numpy(),cmap='turbo',vmin=0,vmax=1);axes.flat[4].set_title('Oracle alpha (uses GT)');axes.flat[4].axis('off');fig.colorbar(p,ax=axes.flat[4],fraction=.025)
    ax=axes.flat[5];ax.axis('off');ax.text(.02,.6,'Analytic MSE upper bound only.\nNot an inference result.\nNo GT is supplied to learned gates.',fontsize=12,transform=ax.transAxes)
    fig.suptitle('Validation019 frame60: oracle complementarity analysis');fig.tight_layout();fig.savefig(folder/'oracle_upper_bound_example.png',dpi=200);plt.close(fig)
if __name__=='__main__':main()
