import os as _release_os
from env import *
import argparse,copy,csv,time,random,math
import numpy as np,torch,lpips
from fusion_core import FusionNet,blend,oracle_alpha,temporal_loss

class PatchData:
    def __init__(self,group,limit=None):
        folder=ROOT/'cache/patches'/group
        info=json.loads((folder/'complete.json').read_text()) if (folder/'complete.json').exists() else {'samples':limit}
        assert info['samples'] and (folder/'complete.json').exists() or (group=='train' and limit is not None)
        assert info.get('fixed_G_registration')==REGISTRATION,'Registration changed: regenerate patches in a new experiment folder'
        self.n=min(limit or info['samples'],info['samples'])
        self.f=np.load(folder/'features.npy',mmap_mode='r');self.im=np.load(folder/'images.npy',mmap_mode='r');self.flow=np.load(folder/'flow.npy',mmap_mode='r');self.mask=np.load(folder/'mask.npy',mmap_mode='r')
    def batch(self,indices,augment=False):
        features=torch.from_numpy(np.array(self.f[indices],dtype=np.float32)).cuda();im=torch.from_numpy(np.array(self.im[indices])).cuda().float()/255
        flow=torch.from_numpy(np.array(self.flow[indices])).cuda();mask=torch.from_numpy(np.array(self.mask[indices])).cuda().float()
        if augment and random.random()<.5:features=features.flip(-1);im=im.flip(-1);flow=flow.flip(-1);flow[:,0]*=-1;mask=mask.flip(-1)
        return features,im,flow,mask
def checkpoint(path,value):
    value['fixed_G_registration']=REGISTRATION
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial');torch.save(value,tmp)
    for _ in range(20):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.1)
    raise PermissionError(str(path))
@torch.no_grad()
def validate(net,data,lossnet=None,with_temporal=False):
    net.eval();mse=0.;baseline=0.;percept=0.;num=0;amean=0.;zero=0.;high=0.;temporal=0.
    for start in range(0,data.n,8):
        f,im,flow,mask=data.batch(np.arange(start,min(start+8,data.n)));alpha=net(f[:,0]);h=blend(im[:,0],im[:,1],alpha);target=im[:,2];area=(slice(None),slice(None),slice(16,-16),slice(16,-16))
        mse+=float((h[area]-target[area]).square().mean())*len(f);baseline+=float((im[:,0][area]-target[area]).square().mean())*len(f)
        if lossnet is not None:percept+=float(lossnet(h*2-1,target*2-1).mean())*len(f)
        if with_temporal:
            previous=blend(im[:,3],im[:,4],net(f[:,1]));valid=mask.clone();valid[:,:,:16]=0;valid[:,:,-16:]=0;valid[:,:,:,:16]=0;valid[:,:,:,-16:]=0
            temporal+=float(temporal_loss(h,previous,target,im[:,5],flow,valid))*len(f)
        amean+=float(alpha.mean())*len(f);zero+=float((alpha==0).float().mean())*len(f);high+=float((alpha>.35).float().mean())*len(f);num+=len(f)
    return {'mse':mse/num,'PSNR_from_patch_MSE':-10*math.log10(mse/num),'baseline_PSNR_from_patch_MSE':-10*math.log10(baseline/num),'lpips':percept/num if lossnet else None,'temporal_residual_L1':temporal/num if with_temporal else None,'alpha_mean':amean/num,'alpha_exact_zero_fraction':zero/num,'alpha_above_035_fraction':high/num}
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--mode',choices=['single','aligned','aligned_dog'],default='aligned_dog');p.add_argument('--steps',type=int,default=8000);p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=.0003);p.add_argument('--width',type=int,default=24);p.add_argument('--init');p.add_argument('--per',type=float,default=0.);p.add_argument('--temp',type=float,default=0.);p.add_argument('--oracle-warmup',type=int,default=0);p.add_argument('--seed',type=int,default=2404);p.add_argument('--train-limit',type=int);a=p.parse_args()
    torch.set_num_threads(4);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    for group in ['train','validation']:
        if group=='train' and a.train_limit:continue
        while not (ROOT/'cache/patches'/group/'complete.json').exists():write_json(ROOT/'training_progress.json',{'stage':'waiting_for_training_patches','group':group,'model':a.name});time.sleep(5)
    train=PatchData('train',a.train_limit);val=PatchData('validation');net=FusionNet(a.mode,a.width).cuda()
    if a.init:
        state=torch.load(a.init,map_location='cpu',weights_only=False);assert state.get('fixed_G_registration')==REGISTRATION;net.load_state_dict(state['params'],strict=True)
    ema=copy.deepcopy(net).eval().requires_grad_(False);optimizer=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1e-10)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.steps,eta_min=a.lr*.1)
    lossnet=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False) if a.per else None
    folder=ROOT/'checkpoints'/a.name;folder.mkdir(parents=True,exist_ok=True);best=float('inf');rows=[];start=time.time();last_losses={};selection='validation temporal residual L1' if a.temp else 'validation patch LPIPS' if a.per else 'validation patch MSE';baseline=validate(net,val,lossnet,bool(a.temp));start_step=0;elapsed_before=0.
    if (folder/'resume.pth').exists():
        saved=torch.load(folder/'resume.pth',map_location='cpu',weights_only=False);assert saved['args']==vars(a),'Changed training arguments require a new model name'
        net.load_state_dict(saved['raw']);ema.load_state_dict(saved['ema']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);start_step=saved['step'];best=saved['best'];rows=saved['history'];elapsed_before=saved['elapsed'];rng.bit_generator.state=saved['rng'];random.setstate(saved['python_rng']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);baseline=saved['baseline'];metrics=saved['metrics']
    write_json(folder/'config.json',{**vars(a),'parameters':sum(p.numel() for p in net.parameters()),'train_patches':train.n,'validation_patches':val.n,'train_clips':'000-018','validation_clip':'019','selection':selection,'initial_validation':baseline,'loss_RGB':'original uint8 /255, FP32','input_features':'FP16 cache -> FP32 tensors','LPIPS_parameters_frozen_but_output_gradient_enabled':bool(a.per),'GT_inference_inputs':False,'common_gradient_loss_scale':1000,'Adam_epsilon':1e-10,'smoke_only_not_final':bool(a.train_limit)})
    for step in range(start_step+1,a.steps+1):
        net.train();indices=rng.integers(0,train.n,size=a.batch);f,im,flow,mask=train.batch(indices,True);alpha=net(f[:,0]);h=blend(im[:,0],im[:,1],alpha);target=im[:,2]
        rec=(h[:,:,16:-16,16:-16]-target[:,:,16:-16,16:-16]).square().mean();per=h.new_zeros(());temp=h.new_zeros(());aux=h.new_zeros(())
        if a.temp:
            prev_alpha=net(f[:,1]);previous=blend(im[:,3],im[:,4],prev_alpha)
            rec=.5*(rec+(previous[:,:,16:-16,16:-16]-im[:,5,:,16:-16,16:-16]).square().mean())
            valid=mask.clone();valid[:,:,:16]=0;valid[:,:,-16:]=0;valid[:,:,:,:16]=0;valid[:,:,:,-16:]=0
            temp=temporal_loss(h,previous,target,im[:,5],flow,valid)
        if a.per:per=lossnet(h*2-1,target*2-1).mean()
        if step<=a.oracle_warmup:aux=(alpha-oracle_alpha(im[:,0],im[:,1],target)).square().mean()
        loss=rec+a.per*per+a.temp*temp+(.01*aux if step<=a.oracle_warmup else 0)
        if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
        optimizer.zero_grad(set_to_none=True);(1000*loss).backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step();scheduler.step()
        with torch.no_grad():
            for ep,pv in zip(ema.parameters(),net.parameters()):ep.lerp_(pv,.005)
        last_losses={'rec':float(rec.detach()),'per':float(per.detach()),'temporal':float(temp.detach()),'aux':float(aux.detach()),'total':float(loss.detach()),'gradient_norm':float(norm)}
        if step==1 or step%50==0:write_json(ROOT/'training_progress.json',{'stage':'training','model':a.name,'step':step,'steps':a.steps,'seconds':elapsed_before+time.time()-start,**last_losses})
        if step==1 or step%500==0 or step==a.steps:
            metrics=validate(ema,val,lossnet,bool(a.temp));score=metrics['temporal_residual_L1'] if a.temp else metrics['lpips'] if a.per else metrics['mse']
            # Prevent selecting a perceptual model whose reconstruction collapses.
            if a.per and metrics['PSNR_from_patch_MSE']<baseline['PSNR_from_patch_MSE']-.5:score=float('inf')
            if a.temp and lossnet and metrics['lpips']>baseline['lpips']*1.05:score=float('inf')
            row={'step':step,'seconds':elapsed_before+time.time()-start,**last_losses,**metrics};rows.append(row);write_json(folder/'history.json',rows)
            if score<best:
                best=score;checkpoint(folder/'best.pth',{'params':{k:v.detach().cpu() for k,v in ema.state_dict().items()},'mode':a.mode,'width':a.width,'step':step,'metrics':metrics,'config':vars(a)})
            print(a.name,json.dumps(row),flush=True)
            checkpoint(folder/'resume.pth',{'args':vars(a),'raw':net.state_dict(),'ema':ema.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'step':step,'best':best,'history':rows,'elapsed':elapsed_before+time.time()-start,'rng':rng.bit_generator.state,'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'baseline':baseline,'metrics':metrics})
    checkpoint(folder/'last.pth',{'params':{k:v.detach().cpu() for k,v in ema.state_dict().items()},'mode':a.mode,'width':a.width,'step':a.steps,'metrics':metrics,'config':vars(a)})
    write_json(folder/'complete.json',{'steps':a.steps,'best_score':best,'selection':selection,'seconds':elapsed_before+time.time()-start,'last_validation':metrics})
if __name__=='__main__':main()
