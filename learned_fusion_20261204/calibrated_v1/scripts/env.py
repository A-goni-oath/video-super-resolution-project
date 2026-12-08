"""All writes/cache locations are confined to the new experiment directory."""
import os as _release_os
from pathlib import Path
import os,sys,json,time
ROOT=Path(__file__).resolve().parents[1];BASE_ROOT=ROOT.parent;PROJECT=BASE_ROOT.parent;DATA=Path(_release_os.environ.get('VSR_DATA_ROOT',str(PROJECT.parent/'project1_video_sr')))
REGISTRATION=json.loads((ROOT/'registration.json').read_text(encoding='utf-8'))
sys.dont_write_bytecode=True
for key,value in {'PYTHONDONTWRITEBYTECODE':'1','TORCH_HOME':str(ROOT/'assets/torch'),'MPLCONFIGDIR':str(ROOT/'runtime/matplotlib'),'CUDA_CACHE_PATH':str(ROOT/'runtime/cuda'),'KERAS_HOME':str(ROOT/'runtime/keras'),'OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OMP_NUM_THREADS':'4','BASICSR_JIT':'False'}.items():os.environ[key]=value
for name in ['assets','runtime','cache','logs','reports','checkpoints']:(ROOT/name).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PROJECT/'third_party/BasicSR'))
_cooldown={}
def write_json(path,value):
    path=Path(path);resolved=path.resolve();assert resolved==ROOT or ROOT in resolved.parents
    if time.monotonic()<_cooldown.get(str(path),0):return
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for i in range(10):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.1)
    _cooldown[str(path)]=time.monotonic()+30
def load_manifest():return json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
def key(c):return c['group']+'/'+c['id'].replace('/','_')
def branch_file(c,branch):return BASE_ROOT/'cache'/branch/c['group']/(c['id'].replace('/','_')+'.npy')
def flow_file(c):return BASE_ROOT/'cache/flow'/c['group']/(c['id'].replace('/','_')+'.npz')
