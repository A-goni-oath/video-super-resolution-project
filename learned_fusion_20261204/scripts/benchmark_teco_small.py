import os as _release_os
from teco_cache import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);a=p.parse_args();c=next(c for c in load_manifest()['clips'] if c['group']=='Vimeo');lr=[read(p) for p in c['lr']];h,w=lr[0].shape[:2];engine=Engine(h,w,a.threads);out=np.empty((len(lr),h*4,w*4,3),np.uint8);times=[]
    for _ in range(4):
        t=time.perf_counter();engine.infer(lr,out);times.append(time.perf_counter()-t)
    engine.session.close();row={'threads':a.threads,'LR_size':[h,w],'frames':7,'warmup_per_clip':5,'measured_seconds':times[1:],'mean_seconds':float(np.mean(times[1:])),'test_GT_used':False,'fresh_process_per_thread_configuration':True};write_json(ROOT/'reports'/('teco_small_threads'+str(a.threads)+'.json'),row);print(json.dumps(row),flush=True)
if __name__=='__main__':main()
