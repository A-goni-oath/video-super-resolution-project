import os as _release_os
from env import *
import numpy as np,cv2,torch,time,concurrent.futures
from metrics_core import quality
def cpu_ssim(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64);stats=np.concatenate((a,b,a*a,b*b,a*b),2);k=cv2.getGaussianKernel(11,1.5);v=cv2.sepFilter2D(stats,-1,k,k)[5:-5,5:-5];ma,mb,ea,eb,eab=np.split(v,5,2);aa=ma*ma;bb=mb*mb;ab=ma*mb
    return float(10*np.log10(255**2/np.mean((a-b)**2))),float((((2*ab+6.5025)*(2*(eab-ab)+58.5225))/((aa+bb+6.5025)*(ea-aa+eb-bb+58.5225))).mean())
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1);rng=np.random.default_rng(2404);gt=rng.integers(0,256,(720,1280,3),dtype=np.uint8);images=[np.clip(gt.astype(np.int16)+rng.integers(-20,21,gt.shape),0,255).astype(np.uint8) for _ in range(6)];quality(images[:2],gt);rows=[]
    t=time.perf_counter();gpu=quality(images,gt);torch.cuda.synchronize();rows.append({'method':'CUDA double grouped separable SSIM','6_images_seconds':time.perf_counter()-t})
    t=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:cpu=list(ex.map(lambda a:cpu_ssim(a,gt),images))
    rows.append({'method':'OpenCV double separable SSIM 3 workers','6_images_seconds':time.perf_counter()-t});assert max(abs(gpu[j][i]-cpu[i][j]) for i in range(6) for j in range(2))<1e-9
    write_json(ROOT/'reports/metric_runtime_diagnostic.json',rows);print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
