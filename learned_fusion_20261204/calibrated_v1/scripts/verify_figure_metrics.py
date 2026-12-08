"""Check that native illustrative PNGs correspond to the recorded frozen evaluations."""
import os as _release_os
from env import *
import sqlite3,numpy as np,cv2
from PIL import Image
from basicsr.metrics.psnr_ssim import calculate_psnr,calculate_ssim
def main():
    cv2.setNumThreads(2);folder=ROOT/'reports/materials/figures';cases=json.loads((folder/'selection_manifest.json').read_text());methods=json.loads((ROOT/'reports/final_HPC/complete.json').read_text())['methods'];db=sqlite3.connect('file:'+str(ROOT/'reports/final_HPC/scores.sqlite')+'?mode=ro',uri=True);rows=[];native_count=0
    for case in cases:
        target=folder/case['folder'];reference=target/(case['reference']+'.png')
        with Image.open(reference) as im:assert im.mode=='RGB';gt=np.array(im);size=im.size
        for method in methods:
            with Image.open(target/(method+'.png')) as im:assert im.mode=='RGB' and im.size==size;sr=np.array(im)
            native_count+=1
            if case['group'] not in ['REDS','Vimeo']:continue
            q=json.loads(db.execute('SELECT quality FROM scores WHERE dataset=? AND clip=? AND method=?',(case['group'],case['clip'],method)).fetchone()[0]);record=next(r for r in q if r['frame']==case['frame']);ps=calculate_psnr(sr,gt,0,test_y_channel=False);ss=calculate_ssim(sr,gt,0,test_y_channel=False);dp=abs(ps-record['psnr']);ds=abs(ss-record['ssim']);assert dp<1e-4 and ds<1e-6,(case['folder'],method,dp,ds);rows.append({'case':case['folder'],'method':method,'PSNR_absolute_difference':dp,'SSIM_absolute_difference':ds})
    write_json(ROOT/'reports/figures_metrics_verified.json',{'native_method_PNGs_checked':native_count,'GT_reference_comparisons':len(rows),'all_RGB_and_common_resolution':True,'PSNR_tolerance_dB':1e-4,'SSIM_tolerance':1e-6,'maximum_PSNR_difference':max(r['PSNR_absolute_difference'] for r in rows),'maximum_SSIM_difference':max(r['SSIM_absolute_difference'] for r in rows),'rows':rows});print('Figure/metric correspondence verified',native_count,'native PNGs;',len(rows),'GT comparisons',flush=True)
if __name__=='__main__':main()
