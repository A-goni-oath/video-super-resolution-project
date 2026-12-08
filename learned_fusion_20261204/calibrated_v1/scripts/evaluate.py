import os as _release_os
from env import *
import argparse,sqlite3,hashlib,time,gc
import numpy as np,torch,cv2,lpips
from fusion_core import FeatureBuilder,FusionNet,oracle_alpha,blend,uint8,warp
from metrics_core import quality,lpips_scores,fid_features,write_csv,perceptual_features,perceptual_distances
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_fid import fid_features_to_statistics,fid_statistics_to_metric,KEY_METRIC_FID
BASES=['BasicVSRPP','TecoGAN_Raw','TecoGAN','Fixed035','Rule035','ConstantValAlpha']
def load_nets(registry):
    nets={};unique={}
    for name,item in registry.items():
        path=Path(item['path']);path=path if path.is_absolute() else PROJECT/path;sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if item.get('sha256') and item['sha256']!=sha:raise RuntimeError('Frozen model checksum changed: '+name)
        if sha not in unique:
            data=torch.load(path,map_location='cpu',weights_only=False);assert data.get('fixed_G_registration')==REGISTRATION,'Fusion checkpoint preprocessing does not match the frozen registration';net=FusionNet(data['mode'],data['width']).cuda().eval().requires_grad_(False);net.load_state_dict(data['params'],strict=True);unique[sha]=net
        nets[name]=unique[sha]
    return nets
@torch.no_grad()
def predictions(builder,t,features,nets):
    b=builder.image('B',t);g=builder.image('G',t);d=g-b
    variance=d.square().mean(0)/4;scale=torch.quantile(variance.flatten(),.99).clamp_min(1e-6);u=(variance/scale).clamp(0,1)
    gray=cv2.cvtColor(b.permute(1,2,0).cpu().numpy(),cv2.COLOR_RGB2GRAY);edge=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1));edge=np.clip(edge/max(float(np.percentile(edge,99)),1e-6),0,1)
    alpha=.35*(1-(.7*u+.3*torch.from_numpy(edge).cuda()).clamp(0,1))
    constant=json.loads((ROOT/'constant_alpha.json').read_text())['alpha']
    out={'BasicVSRPP':b,'TecoGAN_Raw':builder.image('G_raw',t),'TecoGAN':g,'Fixed035':b+.35*d,'Rule035':b+alpha[None]*d,'ConstantValAlpha':b+constant*d};alphas={};cache={}
    for name,net in nets.items():
        if id(net) not in cache:cache[id(net)]=net(features[None])[0]
        a=cache[id(net)];out[name]=blend(b,g,a);alphas[name]=a
    arrays={n:uint8(a.permute(1,2,0).cpu().numpy()) for n,a in out.items()}
    return arrays,alphas
def summarize(db,out,groups,methods,do_fid=False):
    allrows=[]
    for group in groups:
        for name in methods:
            entries=db.execute('SELECT frames,quality,temporal FROM scores WHERE dataset=? AND method=? ORDER BY clip',(group,name)).fetchall()
            if not entries:continue
            q=[r for e in entries for r in json.loads(e[1])];t=[r for e in entries for r in json.loads(e[2])]
            row={'dataset':group,'method':name,'clips':len(entries),'frames':len(q),'temporal_pairs':len(t),'flow_valid_pairs':sum(r['warp_mae'] is not None for r in t)}
            for key in ['psnr','ssim','lpips']:row[key]=float(np.mean([r[key] for r in q]))
            for key in ['tlpips','temporal_residual_L1','warp_mae']:
                values=[r[key] for r in t if r[key] is not None];row[key]=float(np.mean(values)) if values else 'N/A'
            row['alpha_mean']=float(np.mean([r['alpha_mean'] for r in q])) if q and 'alpha_mean' in q[0] else 'N/A'
            row['alpha_above_035_fraction']=float(np.mean([r['alpha_above_035_fraction'] for r in q])) if q and 'alpha_mean' in q[0] else 'N/A'
            cached=db.execute('SELECT value FROM fid WHERE dataset=? AND method=?',(group,name)).fetchone()
            if do_fid and not cached and group in ('REDS','Vimeo'):
                def features(method):
                    return np.concatenate([np.frombuffer(blob,dtype=np.float32).reshape(n,2048) for n,blob in db.execute('SELECT frames,features FROM scores WHERE dataset=? AND method=? ORDER BY clip',(group,method))])
                gf=features('GT');sf=features(name);value=float(fid_statistics_to_metric(fid_features_to_statistics(torch.from_numpy(sf)),fid_features_to_statistics(torch.from_numpy(gf)),False)[KEY_METRIC_FID]);db.execute('INSERT OR REPLACE INTO fid VALUES(?,?,?)',(group,name,value));db.commit();cached=(value,);print('FID',group,name,value,flush=True)
            row['fid']=cached[0] if cached else 'N/A';allrows.append(row)
        write_csv(out/(group+'_summary.csv'),[r for r in allrows if r['dataset']==group])
    write_json(out/'summary.json',allrows);return allrows
def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['validation']);p.add_argument('--models',type=Path,required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);registry=json.loads(a.models.read_text());nets=load_nets(registry);methods=BASES+list(nets);out=ROOT/'reports'/a.output;out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(out/'scores.sqlite',timeout=60);db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS scores(dataset TEXT,clip TEXT,method TEXT,frames INTEGER,quality TEXT,temporal TEXT,features BLOB,PRIMARY KEY(dataset,clip,method))');db.execute('CREATE TABLE IF NOT EXISTS fid(dataset TEXT,method TEXT,value REAL,PRIMARY KEY(dataset,method))');db.execute('CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT)')
    protocol={'manifest_sha256':hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest(),'weights':{n:hashlib.sha256((PROJECT/Path(r['path'])).read_bytes()).hexdigest() for n,r in registry.items()},'source':{n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in ['fusion_core.py','evaluate.py','metrics_core.py']},'groups':a.groups,'limit':a.limit,'quality':'RGB uint8; crop0; PSNR/SSIM float64; LPIPS AlexNetv0.1','flow':'Frozen BasicVSR++ SPyNet from LR, forward/backward + photometric masks; HR flow displacement x4','tLPIPS':'abs(LPIPS(GTprevious,GTcurrent)-LPIPS(SRprevious,SRcurrent)), intra-clip','temporal_residual':'masked mean abs((H-warp(Hprevious))-(Y-warp(Yprevious))), RGB normalized [0,1]','Vimeo_GT':'center only; GT temporal metrics N/A','oracle':'continuous MSE bound only, not deployable and not included as a competing model'}
    protocol['constant_alpha']=json.loads((ROOT/'constant_alpha.json').read_text())
    protocol['TecoGAN_fixed_validation_registration']=REGISTRATION
    protocol['BasicVSRPP_checkpoint_sha256']=hashlib.sha256((ROOT/'assets/basicvsr_plusplus_reds4.pth').read_bytes()).hexdigest()
    protocol['LPIPS_feature_reuse']='Current-frame AlexNet features are reused across quality and within-clip temporal comparisons; direct-forward equivalence tested at tolerance1e-6.'
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();old=db.execute("SELECT v FROM meta WHERE k='signature'").fetchone()
    if old and old[0]!=signature:raise RuntimeError('Evaluation inputs/model/protocol changed; use a new output directory')
    db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('signature',signature));db.commit();write_json(out/'protocol.json',protocol)
    lossnet=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    inception=FeatureExtractorInceptionV3('inception-v3-compat',['2048']).cuda().eval() if any(g in ('REDS','Vimeo') for g in a.groups) else None
    start=time.time();clips=[c for c in load_manifest()['clips'] if c['group'] in a.groups]
    if a.limit:clips=clips[:a.limit]
    for index,c in enumerate(clips):
        done={r[0] for r in db.execute('SELECT method FROM scores WHERE dataset=? AND clip=?',(c['group'],c['id']))}
        if set(methods).issubset(done):continue
        while not branch_file(c,'B').exists() or not branch_file(c,'G').exists() or not flow_file(c).exists():write_json(ROOT/'evaluation_progress.json',{'stage':'waiting_for_test_frozen_outputs','clip':key(c)});time.sleep(5)
        builder=FeatureBuilder(c);q={n:[] for n in methods};ts={n:[] for n in methods};feats={n:[] for n in methods};gtfeatures=[];oracle=[];previous=None;previous_gt=None;previous_encoded=None
        for t in c['gt_indices']:
            x,flow,valid=builder.features(t);images,alphas=predictions(builder,t,x,nets);gt=uint8(builder.gt(t).permute(1,2,0).cpu().numpy());arrays=[images[n] for n in methods]
            ps,ss=quality(arrays,gt);encoded=perceptual_features(lossnet,[gt]+arrays);per=perceptual_distances(lossnet,encoded[1:],[encoded[0]]*len(arrays));ff=fid_features(inception,arrays) if inception else None
            b=builder.image('B',t);g=builder.image('G',t);target=builder.gt(t);oc=blend(b,g,oracle_alpha(b,g,target));omse=float((oc-target).square().mean());oracle.append({'frame':t,'oracle_continuous_psnr':float(-10*np.log10(max(omse,1e-15)))})
            for j,n in enumerate(methods):
                r={'frame':t,'psnr':ps[j],'ssim':ss[j],'lpips':per[j]}
                if n in alphas:r.update({'alpha_mean':float(alphas[n].mean()),'alpha_zero_fraction':float((alphas[n]==0).float().mean()),'alpha_above_035_fraction':float((alphas[n]>.35).float().mean())})
                q[n].append(r)
                if ff is not None:feats[n].append(ff[j])
            if inception:gtfeatures.append(fid_features(inception,[gt])[0])
            if previous is not None:
                gd=perceptual_distances(lossnet,[previous_encoded[0]],[encoded[0]])[0];sd=perceptual_distances(lossnet,previous_encoded[1:],encoded[1:])
                gt_t=torch.from_numpy(gt.transpose(2,0,1).copy()).cuda().float()/255;gp=torch.from_numpy(previous_gt.transpose(2,0,1).copy()).cuda().float()/255;warped_gt,_=warp(gp,flow);gt_res=gt_t-warped_gt
                for j,n in enumerate(methods):
                    cur=torch.from_numpy(images[n].transpose(2,0,1).copy()).cuda().float()/255;prev=torch.from_numpy(previous[n].transpose(2,0,1).copy()).cuda().float()/255;warped,_=warp(prev,flow);res=cur-warped;denom=valid.sum().clamp_min(1)
                    has_valid=bool(valid.any());ts[n].append({'frame':t,'tlpips':abs(gd-sd[j]),'temporal_residual_L1':float(((res-gt_res).abs().mean(0,keepdim=True)*valid).sum()/denom) if has_valid else None,'warp_mae':float((res.abs().mean(0,keepdim=True)*valid).sum()/denom) if has_valid else None,'valid_fraction':float(valid.mean())})
            previous=images;previous_gt=gt;previous_encoded=encoded
        for n in methods:
            ff=np.asarray(feats[n],np.float32).tobytes() if feats[n] else b'';db.execute('INSERT OR REPLACE INTO scores VALUES(?,?,?,?,?,?,?)',(c['group'],c['id'],n,len(q[n]),json.dumps(q[n]),json.dumps(ts[n]),ff))
        db.execute('INSERT OR REPLACE INTO scores VALUES(?,?,?,?,?,?,?)',(c['group'],c['id'],'GT',len(oracle),json.dumps(oracle),'[]',np.asarray(gtfeatures,np.float32).tobytes() if gtfeatures else b''));db.commit()
        state={'stage':'evaluation','clip':key(c),'completed':index+1,'total':len(clips),'seconds':time.time()-start};write_json(ROOT/'evaluation_progress.json',state)
        if index%25==0 or c['group']!='Vimeo':print(json.dumps(state),flush=True);summarize(db,out,a.groups,methods)
        del builder,previous,previous_gt,x,encoded,previous_encoded;gc.collect()
    summaries=summarize(db,out,a.groups,methods,not a.limit)
    write_json(out/'complete.json',{'groups':a.groups,'clips':len(clips),'methods':methods,'limited_pilot':a.limit,'seconds':time.time()-start});print(json.dumps(summaries),flush=True)
if __name__=='__main__':main()
