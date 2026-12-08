"""Detected-region crop SSIM for the REDS000 four-way ablation."""
import os as _release_os
from pathlib import Path
import sys
import cv2
import numpy as np
from basicsr.metrics import calculate_ssim
from evaluate_adaptive_hybrid_reds000 import indexed_frames,write_csv
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])));R=P/'results/region_hybrid_v3/000'
def main():
    gt=indexed_frames(Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000')))
    dirs={'V2':P/'results/adaptive_hybrid_detail_v2/REDS_000','Protection':R/'V3_Protection','Texture':R/'V3_Texture','Combined':R/'V3_Combined'}
    rows=[]
    for f in sorted(gt):
        ref=cv2.imread(str(gt[f]))
        ims={n:cv2.imread(str(d/f'{f}.png')) for n,d in dirs.items()}
        for area in ['FaceMask','TextCandidateMask']:
            mask=cv2.imread(str(R/area/f'{f}.png'),0)
            _,_,boxes,_=cv2.connectedComponentsWithStats((mask>127).astype(np.uint8))
            for x,y,w,h,count in boxes[1:]:
                if min(w,h)<11:continue
                for name,im in ims.items():
                    rows.append({'frame':f,'region':area,'method':name,'region_pixels':int(count),'crop_ssim':float(calculate_ssim(im[y:y+h,x:x+w],ref[y:y+h,x:x+w],crop_border=0,test_y_channel=False))})
    write_csv(P/'metrics/region_hybrid_v3/region_crop_ssim.csv',rows)
    print('Region SSIM crops:',len(rows),flush=True)
if __name__=='__main__':main()
