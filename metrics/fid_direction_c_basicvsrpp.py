"""Canonical content-keyed FID for the four formal Direction C variants."""
import os as _release_os
from pathlib import Path
import sys
import torch
import evaluate_fid_reds4 as fid
P=Path(__file__).resolve().parents[1]
NAMES=('BasicVSRPP','BPPFixed035','BPPRiskHybrid','BPPRegionHybrid')
def folder(method,seq):
    return P/f'results/basicvsrpp_course/{seq}' if method=='BasicVSRPP' else P/f'results/direction_c_basicvsrpp/{seq}/{method}'
if __name__=='__main__':
    torch.set_num_threads(4)
    fid.METHODS=NAMES;fid.method_dir=folder
    fid.DATA_ROOT=P.parent/'project1_video_sr';fid.CACHE_DIR=P/'metrics/fid_cache'
    sys.argv=['fid','--output-dir',str(P/'metrics/direction_c_basicvsrpp/fid')]
    fid.main()
