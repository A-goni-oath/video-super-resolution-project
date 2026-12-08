"""Private paths for the native-pixel Wild experiment; never write old results."""
import os as _release_os
from pathlib import Path
import os, sys, json, time
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
DATA = Path(_release_os.environ.get('VSR_DATA_ROOT',str(PROJECT.parent/'project1_video_sr')))
ORIGINAL = PROJECT / 'learned_fusion_20261204'
FORMAL = ORIGINAL / 'calibrated_v1'
REGISTRATION = json.loads((FORMAL/'registration.json').read_text(encoding='utf-8'))
sys.dont_write_bytecode = True
for key, value in {
    'PYTHONDONTWRITEBYTECODE':'1', 'TORCH_HOME':str(ROOT/'runtime/torch'),
    'MPLCONFIGDIR':str(ROOT/'runtime/matplotlib'),
    'CUDA_CACHE_PATH':str(ROOT/'runtime/cuda'), 'KERAS_HOME':str(ROOT/'runtime/keras'),
    'OPENBLAS_NUM_THREADS':'4', 'MKL_NUM_THREADS':'4', 'OMP_NUM_THREADS':'4',
    'BASICSR_JIT':'False'
}.items(): os.environ[key] = value
for name in ['cache','logs','results','runtime','assets','figures','videos']:
    (ROOT/name).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PROJECT/'third_party/BasicSR'))
def write_json(path, value):
    path = Path(path)
    if ROOT.resolve() not in path.resolve().parents:
        raise ValueError('Write outside this experiment rejected: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)
def load_manifest(): return json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
def key(c): return c['group']+'/'+c['id'].replace('/','_')
def branch_file(c, branch): return ROOT/'cache'/branch/c['group']/(c['id']+'.npy')
def flow_file(c): return ROOT/'cache/flow'/c['group']/(c['id']+'.npz')
