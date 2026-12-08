import os as _release_os
from env import *
import hashlib
def main():
    clips=[]
    for group,ids,gtroot,lrroot in [('validation',['019'],'train_sample_sharp','train_sample_bicubic'),('train',[f'{i:03d}' for i in range(19)],'train_sample_sharp','train_sample_bicubic'),('REDS',[p.name for p in sorted((DATA/'val_sharp').iterdir()) if p.is_dir()],'val_sharp','val_sharp_bicubic')]:
        for ident in ids:
            lr=sorted((DATA/lrroot/ident).glob('*.png'));gt=sorted((DATA/gtroot/ident).glob('*.png'))
            assert len(lr)==len(gt)==100 and [f.name for f in lr]==[f.name for f in gt]
            clips.append({'group':group,'id':ident,'lr':[str(f.relative_to(DATA)) for f in lr],'gt':[str(f.relative_to(DATA)) for f in gt],'gt_indices':list(range(len(gt))),'frames':len(lr)})
    ids=[x.strip() for x in (DATA/'vimeo90k_test/sep_testlist.txt').read_text().splitlines() if x.strip()]
    for ident in ids:
        lr=[DATA/'vimeo90k_test/low_resolution'/ident/f'im{i}.png' for i in range(1,8)];gt=DATA/'vimeo90k_test/target'/ident/'im4.png';assert all(f.is_file() for f in lr) and gt.is_file()
        clips.append({'group':'Vimeo','id':ident,'lr':[str(f.relative_to(DATA)) for f in lr],'gt':[str(gt.relative_to(DATA))],'gt_indices':[3],'frames':7})
    for group,root in [('Wild-self',PROJECT/'archives/wild_video_replaced_20261121_1245/project1_video_sr_wild_video'),('Wild-stock',DATA/'wild_video')]:
        lr=sorted((root/'lr_frames/wild_01').glob('*.png'))
        if lr:clips.append({'group':group,'id':'wild_01','lr':[str(f) for f in lr],'gt':[],'gt_indices':[],'frames':len(lr)})
    payload={'source_plan':'source_plan.txt','training':'train_sample000-018; validation019; no test-dependent selection','clips':clips,'test_scope':{'REDS':3000,'Vimeo_center_GT':len(ids)},'training_patch_seed':2404}
    write_json(ROOT/'manifest.json',payload);print('Manifest',len(clips),'clips',flush=True)
if __name__=='__main__':main()
