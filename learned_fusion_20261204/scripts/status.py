import os as _release_os
from env import *
from datetime import datetime,timezone,timedelta
import shutil
def main():
    def read(name):
        p=ROOT/name
        try:return json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError):return {}
    state=read('pipeline_state.json');train=read('training_progress.json');row={'time_China':datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S'),'pipeline':state.get('stage'),'training':{k:train.get(k) for k in ['model','step','steps']},'free_GiB':round(shutil.disk_usage(ROOT).free/1024**3,1)}
    for name,filename in [('BPP','bpp_progress.json'),('Teco_test0','teco_test_s0of2_progress.json'),('Teco_test1','teco_test_s1of2_progress.json'),('evaluation','evaluation_progress.json')]:
        r=read(filename);row[name]={k:r[k] for k in ['clip','completed','total'] if k in r}
    model=train.get('model');history=read('checkpoints/'+model+'/history.json') if model else []
    if history:row['last_patch_validation']={k:history[-1].get(k) for k in ['step','PSNR_from_patch_MSE','lpips','temporal_residual_L1','alpha_mean']}
    if state.get('stage')=='failed':row['error']=state.get('error')
    print(json.dumps(row,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
