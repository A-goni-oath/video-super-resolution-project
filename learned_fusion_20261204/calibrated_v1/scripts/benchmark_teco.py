import os as _release_os
from env import *
import time,json,numpy as np
from teco_cache import Engine,read
def main():
    clip=next(c for c in load_manifest()['clips'] if c['group']=='validation');frames=[read(f) for f in clip['lr'][:7]];rows=[]
    for threads in (8,12,4):
        engine=Engine(frames[0].shape[0],frames[0].shape[1],threads);out=np.empty((7,720,1280,3),np.uint8);start=time.perf_counter();engine.infer(frames,out);seconds=time.perf_counter()-start
        rows.append({'CPU_threads':threads,'seconds_for_7frames_plus_5warmup':seconds});print(json.dumps(rows[-1]),flush=True);engine.session.close()
    write_json(ROOT/'reports/teco_runtime_benchmark.json',rows)
if __name__=='__main__':main()
