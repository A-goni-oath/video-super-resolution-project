"""Validate main-19 completion independently of progress messages and deferred ablations."""
import os as _release_os
from pathlib import Path
import csv,json,math,sqlite3,hashlib
P=Path(__file__).resolve().parents[1];M=P/'metrics/hpc_samples'
def main():
    registry=json.loads((M/'experiment_registry.json').read_text(encoding='utf-8'))
    names={r['method'] for r in registry['experiments'] if r['role']=='main'};assert len(names)==19
    assert json.loads((M/'run_selection.json').read_text())['run_ablations'] is False
    db=sqlite3.connect('file:'+str(M/'scores.sqlite')+'?mode=ro',uri=True);checks=[]
    for ds,filename,nclips,nframes,npairs in [('REDS-sample','REDS_sample_results.csv',30,3000,2970),('Vimeo-LR','Vimeo_LR_results.csv',7824,7824,0)]:
        with (M/filename).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==19 and {r['method'] for r in rows}==names
        for row in rows:
            name=row['method'];assert row['status']=='complete',row
            assert int(row['clips_completed'])==int(row['clips_expected'])==nclips
            assert int(row['evaluated_frames'])==int(row['expected_frames'])==nframes
            count,total=db.execute('SELECT COUNT(*),SUM(n) FROM scores WHERE dataset=? AND method=?',(ds,name)).fetchone();assert (count,total)==(nclips,nframes)
            fid=db.execute('SELECT value FROM fid WHERE dataset=? AND method=?',(ds,name)).fetchone();assert fid and abs(fid[0]-float(row['fid']))<1e-10
            assert all(math.isfinite(float(row[k])) for k in ('psnr','ssim','lpips','fid'))
            assert int(row['temporal_pairs'])==npairs
            if ds=='Vimeo-LR':assert all(row[k]=='N/A' for k in ('tlpips','gt_twe','warp_mae'))
            else:assert all(math.isfinite(float(row[k])) for k in ('tlpips','gt_twe','warp_mae'))
        for extra in registry['experiments']:
            if extra['role']!='main':assert db.execute('SELECT COUNT(*) FROM scores WHERE dataset=? AND method=?',(ds,extra['method'])).fetchone()[0]==0
        checks.append({'dataset':ds,'completed_main_methods':19,'clips_per_method':nclips,'GT_frames_per_method':nframes,'GT_temporal_pairs_per_method':npairs,'fid_methods':19,'table_sha256':hashlib.sha256((M/filename).read_bytes()).hexdigest(),'deferred_ablation_score_records':0})
    state=json.loads((M/'suite_state.json').read_text());assert state['stage']=='main_19_complete' and state['state']=='complete'
    result={'date':'2026-11-25','scope':'19 main methods on both complete HPC samples','complete':True,'checks':checks,'deferred_ablations':30,'models_or_metrics_retrained_or_reselected':False,'note':'Vimeo has center GT only; no fabricated GT temporal metrics. This does not claim 49-experiment completion.'}
    (M/'main_19_completion_verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
