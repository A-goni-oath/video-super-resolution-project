"""Publisher-only downloads with frozen hash checks; no user credentials needed."""
from pathlib import Path
import urllib.request,json,hashlib,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def fetch(url,dest,expected=None):
 dest=ROOT/dest;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.is_file() and (not expected or sha(dest)==expected):print('Already present:',dest.relative_to(ROOT));return dest
 tmp=dest.with_suffix(dest.suffix+'.partial')
 print('Downloading',url,flush=True)
 req=urllib.request.Request(url,headers={'User-Agent':'VSR-course-reproduction'})
 with urllib.request.urlopen(req,timeout=120) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f)
 if expected and sha(tmp)!=expected:raise RuntimeError('Checksum mismatch; retained .partial for inspection: '+str(tmp))
 tmp.replace(dest);return dest
registry=json.loads((ROOT/'published_results/hpc_baselines/experiment_registry.json').read_text())['checkpoint_files']
drive={'EDSR':'1bCK6cFYU01uJudLgUUe-jgx-tZ3ikOWn','EDSR-L':'1GCi30YYCzgMCcgheGWGusP9aWKOAy5vl','EDVR':'127KXEjlCwfoPC1aXyDkluNwr9elwyHNb'}
for name,id in drive.items():
 item=registry[name];dest=ROOT/item['path']
 if dest.exists() and sha(dest)==item['sha256']:continue
 dest.parent.mkdir(parents=True,exist_ok=True)
 import gdown
 tmp=dest.with_suffix('.partial');gdown.download(id=id,output=str(tmp),quiet=False)
 if not tmp.exists() or sha(tmp)!=item['sha256']:raise RuntimeError('Publisher checkpoint checksum mismatch: '+name)
 tmp.replace(dest)
item=registry['BasicVSRPP']
url='https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth'
bpp=fetch(url,item['path'],item['sha256'])
shared=ROOT/'learned_fusion_20261204/assets/basicvsr_plusplus_reds4.pth';shared.parent.mkdir(parents=True,exist_ok=True)
if not shared.exists() or sha(shared)!=item['sha256']:shutil.copyfile(bpp,shared)
fetch('https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx','downloads/opencv_detectors/face_detection_yunet_2023mar.onnx')
fetch('https://huggingface.co/opencv/text_detection_ppocr/resolve/main/text_detection_cn_ppocrv3_2023may.onnx','downloads/opencv_detectors/text_detection_cn_ppocrv3_2023may.onnx')
modeldir=ROOT/'third_party/TecoGAN/model';modeldir.mkdir(parents=True,exist_ok=True)
expected=registry['TecoGAN']['files']
if not all((ROOT/Path(k.replace('\\','/'))).exists() and sha(ROOT/Path(k.replace('\\','/')))==v for k,v in expected.items()):
 archive=fetch('https://ge.in.tum.de/download/data/TecoGAN/model.zip','downloads/tecogan_model.zip')
 with zipfile.ZipFile(archive) as z:
  for filename,digest in expected.items():
   name=Path(filename.replace('\\','/')).name;matches=[n for n in z.namelist() if Path(n).name==name]
   assert len(matches)==1,name
   dest=modeldir/name;tmp=dest.with_suffix(dest.suffix+'.partial');tmp.write_bytes(z.read(matches[0]))
   assert sha(tmp)==digest,'TecoGAN checksum mismatch: '+name
   tmp.replace(dest)
print('Original checkpoint checksums verified. Read docs/ASSETS.md for model/dataset terms.')
