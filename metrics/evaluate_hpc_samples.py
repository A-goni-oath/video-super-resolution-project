"""Complete, resumable, dataset-separated evaluation of frozen project experiments.

SQLite commits per clip. FID uses saved canonical 2048-D features, not a small
ad-hoc image subset. Vimeo scores center GT only and reports GT temporal N/A.
"""
import os as _release_os
from pathlib import Path
import sys,os,json,csv,hashlib,sqlite3,argparse,time,gc
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[variable]='4'
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'downloads/opencv_region_runtime'));sys.path.insert(0,str(P/'src'))
import cv2,numpy as np,torch,lpips
from basicsr.metrics import calculate_psnr,calculate_ssim
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_fid import fid_features_to_statistics,fid_statistics_to_metric,KEY_METRIC_FID
from hpc_sample_variants import MAIN,Variants,recipes
from hpc_sample_inference import cache_path,read
from hpc_quality_cuda import quality_batch
from evaluate_temporal_consistency import estimate_flow,create_valid_mask,warp_to_current,masked_mean
D=Path(_release_os.environ.get('VSR_DATA_ROOT',str(P.parent/'project1_video_sr')));ROOT=P/'metrics/hpc_samples'

def atomic_json(path,value):
    from hpc_atomic_io import write_progress
    write_progress(path,value)
def connect(out,protocol):
    out.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(out/'scores.sqlite',timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS scores(dataset TEXT,clip TEXT,method TEXT,n INTEGER,quality TEXT,temporal TEXT,features BLOB,PRIMARY KEY(dataset,clip,method))')
    db.execute('CREATE TABLE IF NOT EXISTS fid(dataset TEXT,method TEXT,value REAL,PRIMARY KEY(dataset,method))')
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    old=db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
    if old and old[0]!=signature and db.execute('SELECT COUNT(*) FROM scores').fetchone()[0]:raise RuntimeError('Protocol/code/data changed: use a new output directory; refusing mixed results')
    db.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('signature',signature));db.commit()
    atomic_json(out/'evaluation_protocol.json',protocol);return db
def completed(db,ds,clip):return {r[0] for r in db.execute('SELECT method FROM scores WHERE dataset=? AND clip=?',(ds,clip))}
def put(db,c,n,qs,ts,features):
    f=np.asarray(features,dtype=np.float32).reshape(-1,2048)
    db.execute('INSERT OR REPLACE INTO scores VALUES(?,?,?,?,?,?,?)',(c['dataset'],c['clip'],n,len(f),json.dumps(qs),json.dumps(ts),f.tobytes()))
def tensor(arr):return torch.from_numpy(np.stack(arr).transpose(0,3,1,2).copy()).cuda()
def percept(model,a,b):
    values=[]
    with torch.inference_mode():
        for start in range(0,len(a),4):values+=model(tensor(a[start:start+4]).float()/127.5-1,tensor(b[start:start+4]).float()/127.5-1).flatten().cpu().tolist()
    return values
def inception(model,images):
    values=[]
    with torch.inference_mode():
        for start in range(0,len(images),8):values.append(model(tensor(images[start:start+8]))[0].cpu().numpy())
    return np.concatenate(values)
def summarize(db,out,manifest,methods,final_fid=False):
    for dataset,filename in [('REDS-sample','REDS_sample_results.csv'),('Vimeo-LR','Vimeo_LR_results.csv')]:
        expected=[c for c in manifest['clips'] if c['dataset']==dataset];rows=[]
        expected_frames=sum(len(c['gt']) for c in expected)
        for method in methods:
            entries=db.execute('SELECT n,quality,temporal FROM scores WHERE dataset=? AND method=? ORDER BY clip',(dataset,method)).fetchall()
            q=[r for e in entries for r in json.loads(e[1])];t=[r for e in entries for r in json.loads(e[2])]
            full=len(entries)==len(expected) and len(q)==expected_frames and (dataset=='Vimeo-LR' or len(t)==2970)
            row={'dataset':dataset,'method':method,'clips_completed':len(entries),'clips_expected':len(expected),'evaluated_frames':len(q),'expected_frames':expected_frames,'status':'complete' if full else 'partial' if entries else 'pending'}
            for k in ('psnr','ssim','lpips'):row[k]=float(np.mean([r[k] for r in q])) if q else ''
            cached=db.execute('SELECT value FROM fid WHERE dataset=? AND method=?',(dataset,method)).fetchone()
            if not cached and final_fid and full:
                gt=db.execute("SELECT n,features FROM scores WHERE dataset=? AND method='GT' ORDER BY clip",(dataset,)).fetchall()
                assert len(gt)==len(expected)
                gf=np.concatenate([np.frombuffer(blob,dtype=np.float32).reshape(n,2048) for n,blob in gt])
                sr_features=db.execute('SELECT n,features FROM scores WHERE dataset=? AND method=? ORDER BY clip',(dataset,method)).fetchall()
                sf=np.concatenate([np.frombuffer(blob,dtype=np.float32).reshape(n,2048) for n,blob in sr_features])
                value=float(fid_statistics_to_metric(fid_features_to_statistics(torch.from_numpy(sf)),fid_features_to_statistics(torch.from_numpy(gf)),False)[KEY_METRIC_FID])
                db.execute('INSERT OR REPLACE INTO fid VALUES(?,?,?)',(dataset,method,value));db.commit();cached=(value,)
                print('FID',dataset,method,value,flush=True)
            row['fid']=cached[0] if cached else ''
            if full and not cached:row['status']='quality_complete_FID_pending'
            for k in ('tlpips','gt_twe','warp_mae'):row[k]=float(np.mean([r[k] for r in t])) if t else 'N/A' if dataset=='Vimeo-LR' else ''
            row['temporal_pairs']=len(t);row['missing_reason']='Only im4 GT is supplied; GT-referenced temporal metrics unavailable' if dataset=='Vimeo-LR' else ''
            row['checkpoint']='params_ema @ 10000, selected on train_sample/019 after a completed 30000-iteration run' if method=='EDSR-Finetuned-10k' else 'See frozen experiment registry'
            row['training_data']='REDS train_sample/000-018 only' if method=='EDSR-Finetuned-10k' else 'Official pretrained / deterministic processing; no new training'
            rows.append(row)
        for dest,selected in [(filename,[r for r in rows if r['method'] in MAIN]),(filename.replace('_results.csv','_all_experiments.csv'),rows)]:
            temp=out/(dest+'.tmp')
            with temp.open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(selected)
            from hpc_atomic_io import replace_export
            replace_export(temp,out/dest)
    db.execute('PRAGMA wal_checkpoint(PASSIVE)')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=['REDS-sample','Vimeo-LR']);parser.add_argument('--methods',nargs='+');parser.add_argument('--all-experiments',action='store_true');parser.add_argument('--phase',choices=['all','main','ablations'],default='all');parser.add_argument('--limit',type=int);parser.add_argument('--smoke-frames',type=int);parser.add_argument('--output-dir',type=Path,default=ROOT);parser.add_argument('--summarize-only',action='store_true');a=parser.parse_args()
    if a.smoke_frames and not a.limit:raise ValueError('--smoke-frames requires an explicit --limit; never truncate a full evaluation')
    torch.set_num_threads(4);cv2.setNumThreads(2)
    manifest=json.loads((ROOT/'dataset_manifest.json').read_text(encoding='utf-8'))
    if manifest['training']['byte_identical_overlap_with_test']:raise RuntimeError('Training/test duplicate files found: resolve before final testing')
    methods=list(a.methods or (recipes() if a.all_experiments else MAIN))
    protocol={'manifest_sha256':(ROOT/'dataset_manifest.sha256').read_text().strip(),'source':'Course HPC downloads, confirmed by user 2026-11-23','methods':methods,'recipes':recipes(),'RGB':True,'crop_border':0,'scale':4,'LPIPS':'AlexNet v0.1, input [-1,1]','FID':'torch-fidelity inception-v3-compat 2048, RGB uint8, all available GT frames; computed only on complete scope','tLPIPS':'abs(LPIPS(GTprev,GTcur)-LPIPS(SRprev,SRcur)), within each sequence only','Vimeo_GT':'im4 only; no fabricated GT temporal metrics','OpenCV':cv2.__version__,'code_sha256':{name:hashlib.sha256((P/name).read_bytes()).hexdigest() for name in ['src/hpc_sample_variants.py','src/hpc_sample_inference.py','metrics/evaluate_hpc_samples.py']},'scope_limit':a.limit,'training':'No retraining; EDSR FT uses fixed iteration10000 params_ema selected on independent train_sample/019','adaptation':'V3/V4 legacy masks keep 640x360 detector/tracker coordinates and map to actual HR width/height; no hard-coded 1280x720 masks on Vimeo.'}
    protocol['code_sha256']['metrics/hpc_quality_cuda.py']=hashlib.sha256((P/'metrics/hpc_quality_cuda.py').read_bytes()).hexdigest()
    protocol['PSNR_SSIM_implementation']='Float64 CUDA, BasicSR PSNR and SSIM equations; 11x11 sigma1.5 valid Gaussian window; checked against CPU reference to 1e-10 tolerance'
    protocol['checkpoint_registry_sha256']=hashlib.sha256((ROOT/'experiment_registry.json').read_bytes()).hexdigest()
    protocol['smoke_frame_limit']=a.smoke_frames
    db=connect(a.output_dir,protocol)
    if a.summarize_only:summarize(db,a.output_dir,manifest,methods,True);return
    model=lpips.LPIPS(net='alex',version='0.1').cuda().eval();feature_model=FeatureExtractorInceptionV3('inception-v3-compat',['2048']).cuda().eval()
    start=time.time();state={'state':'running','stage':'evaluation','phase':a.phase,'datasets':a.datasets}
    for ds in a.datasets:
        clips=[c for c in manifest['clips'] if c['dataset']==ds]
        if a.limit:clips=clips[:a.limit]
        for number,c in enumerate(clips):
            done=completed(db,ds,c['clip']);todo=[n for n in methods if n not in done and (a.phase=='all' or (n in MAIN)==(a.phase=='main'))]
            if not todo:continue
            branches={}
            for method in ('EDSR','EDSR-L','EDSR-Finetuned-10k','EDVR','BasicVSRPP','TecoGAN'):
                path=cache_path(c,method)
                if not path.is_file():raise FileNotFoundError(f'{path}: complete inference stage before this evaluator')
                with np.load(path) as data:branches[method]=data['images']
            low=[read(D/p) for p in c['lr']];gt=[read(D/p) for p in c['gt']]
            for method,images in branches.items():
                assert images.shape[1:]==gt[0].shape,(method,c['clip'],images.shape,gt[0].shape)
            generator=Variants(low,branches,todo);quality={n:[] for n in todo};temporal={n:[] for n in todo};features={n:[] for n in todo}
            gtfeatures=[];previous={};previous_gt=None;gt_missing='GT' not in done
            stateful=[n for n in todo if n=='TrackedProtectionV4' or recipes()[n]['family']=='smooth']
            if ds=='Vimeo-LR' and stateful:
                generator.methods=stateful
                for i in range(3):generator.frame(i)
                generator.methods=todo
            indices=c['evaluated_indices'][:a.smoke_frames] if a.smoke_frames else c['evaluated_indices']
            for counter,i in enumerate(indices):
                reference=gt[counter];images=generator.frame(i);names=list(images)
                arrays=[images[n] for n in names]
                distances=percept(model,arrays,[reference]*len(arrays));feat=inception(feature_model,arrays)
                psnr_values,ssim_values=quality_batch(arrays,[reference]*len(arrays))
                if gt_missing:gtfeatures.append(inception(feature_model,[reference])[0])
                for j,n in enumerate(names):
                    quality[n].append({'frame':i,'psnr':psnr_values[j],'ssim':ssim_values[j],'lpips':distances[j]});features[n].append(feat[j])
                if previous_gt is not None:
                    gt_distance=percept(model,[previous_gt],[reference])[0]
                    sr_distance=percept(model,[previous[n] for n in names],arrays)
                    forward,backward=estimate_flow(previous_gt.astype(np.float32),reference.astype(np.float32));valid=create_valid_mask(forward,backward)
                    gt_change=reference.astype(np.float32)-warp_to_current(previous_gt.astype(np.float32),backward)
                    for j,n in enumerate(names):
                        change=images[n].astype(np.float32)-warp_to_current(previous[n].astype(np.float32),backward)
                        temporal[n].append({'previous_frame':i-1,'frame':i,'tlpips':abs(gt_distance-sr_distance[j]),'gt_twe':masked_mean(np.mean(np.abs(change-gt_change),axis=2),valid),'warp_mae':masked_mean(np.mean(np.abs(change),axis=2),valid)})
                previous=images;previous_gt=reference
                if counter%10==0:atomic_json(a.output_dir/'evaluation_progress.json',{'state':'running','stage':'evaluation','dataset':ds,'clip':c['clip'],'frame_in_clip':counter+1,'frames_in_clip':len(indices),'methods':len(todo),'elapsed_seconds':time.time()-start})
            if gt_missing:put(db,c,'GT',[],[],gtfeatures)
            for n in todo:put(db,c,n,quality[n],temporal[n],features[n])
            db.commit()
            state={'state':'running','stage':'evaluation','dataset':ds,'clip':c['clip'],'clips_visited':number+1,'clips_in_scope':len(clips),'elapsed_seconds':time.time()-start,'methods':len(methods)}
            atomic_json(a.output_dir/'evaluation_progress.json',state)
            if number%25==0 or ds=='REDS-sample':print(json.dumps(state),flush=True)
            if number%100==0 or ds=='REDS-sample':summarize(db,a.output_dir,manifest,methods)
            del branches,generator,quality,temporal,features,previous;gc.collect()
        summarize(db,a.output_dir,manifest,methods,not a.limit)
    atomic_json(a.output_dir/'evaluation_progress.json',{**state,'state':'smoke_complete' if a.limit else 'phase_complete','phase':a.phase})
if __name__=='__main__':main()
