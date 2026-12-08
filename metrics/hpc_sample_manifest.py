"""Inventory the complete course HPC downloads without sampling or modifying data."""
import os as _release_os
from pathlib import Path
import hashlib,json,csv
from PIL import Image
P=Path(__file__).resolve().parents[1];D=Path(_release_os.environ.get('VSR_DATA_ROOT',str(P.parent/'project1_video_sr')));OUT=P/'metrics/hpc_samples'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True);clips=[];test_hashes={};sizes={}
    for folder in sorted((D/'val_sharp').iterdir()):
        if not folder.is_dir():continue
        gt=sorted(folder.glob('*.png'));lr=sorted((D/'val_sharp_bicubic'/folder.name).glob('*.png'))
        assert [p.name for p in lr]==[p.name for p in gt]
        hashes=[]
        for low,high in zip(lr,gt):
            with Image.open(low) as a,Image.open(high) as b:
                assert a.size[0]*4==b.size[0] and a.size[1]*4==b.size[1];sizes['REDS-sample']=[list(a.size),list(b.size)]
            gh=digest(high);test_hashes[gh]=str(high.relative_to(D));hashes.append([digest(low),gh])
        clips.append({'dataset':'REDS-sample','clip':folder.name,'lr':[str(p.relative_to(D)) for p in lr],'gt':[str(p.relative_to(D)) for p in gt],'evaluated_indices':list(range(len(gt))),'sha256_pairs':hashes})
    listed=[s.strip() for s in (D/'vimeo90k_test/sep_testlist.txt').read_text().splitlines() if s.strip()]
    actual={p.relative_to(D/'vimeo90k_test/low_resolution').as_posix() for p in (D/'vimeo90k_test/low_resolution').glob('*/*') if p.is_dir()}
    assert set(listed)==actual and len(listed)==len(set(listed))
    for i,clip in enumerate(listed):
        lr=[D/'vimeo90k_test/low_resolution'/clip/f'im{j}.png' for j in range(1,8)]
        gt=sorted((D/'vimeo90k_test/target'/clip).glob('*.png'));assert [p.name for p in gt]==['im4.png']
        with Image.open(lr[3]) as a,Image.open(gt[0]) as b:
            assert a.size[0]*4==b.size[0] and a.size[1]*4==b.size[1];sizes['Vimeo-LR']=[list(a.size),list(b.size)]
        lh=[digest(p) for p in lr];gh=digest(gt[0]);test_hashes[gh]=str(gt[0].relative_to(D))
        clips.append({'dataset':'Vimeo-LR','clip':clip,'lr':[str(p.relative_to(D)) for p in lr],'gt':[str(gt[0].relative_to(D))],'evaluated_indices':[3],'lr_sha256':lh,'gt_sha256':[gh]})
        if i%1000==0:print('Inventory Vimeo',i,'/',len(listed),flush=True)
    overlap=[];train_count=0;validation_count=0
    for path in (D/'train_sample_sharp').glob('*/*.png'):
        train_count+=path.parent.name!='019';validation_count+=path.parent.name=='019'
        sha=digest(path)
        if sha in test_hashes:overlap.append({'training_or_validation':str(path.relative_to(D)),'test':test_hashes[sha]})
    payload={'provenance':'User confirmed on 2026-11-23 that these local files were downloaded from the course HPC; no remote HPC comparison performed.','data_root':str(D),'datasets':{'REDS-sample':{'clips':30,'lr_frames':3000,'gt_frames':3000,'temporal_pairs':2970,'sizes':sizes['REDS-sample']},'Vimeo-LR':{'clips':len(listed),'lr_frames':7*len(listed),'gt_frames':len(listed),'temporal_GT_available':False,'sizes':sizes['Vimeo-LR']}},'training':{'dataset':'train_sample_sharp with paired train_sample_bicubic','train_000_018':train_count,'validation_019':validation_count,'byte_identical_overlap_with_test':overlap,'limit':'Exact file SHA256 check only; not a perceptual near-duplicate or official pretraining overlap audit.'},'clips':clips}
    assert len([c for c in clips if c['dataset']=='REDS-sample'])==30 and sum(len(c['gt']) for c in clips if c['dataset']=='REDS-sample')==3000
    encoded=json.dumps(payload,ensure_ascii=False,indent=2).encode();(OUT/'dataset_manifest.json').write_bytes(encoded)
    (OUT/'dataset_manifest.sha256').write_text(hashlib.sha256(encoded).hexdigest()+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in payload.items() if k!='clips'},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
