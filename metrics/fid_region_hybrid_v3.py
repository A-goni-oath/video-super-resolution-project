"""Content-keyed REDS4 FID for two fixed region-aware candidates."""
import os as _release_os
from pathlib import Path
import sys
import evaluate_fid_reds4 as fid
P=Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
if __name__=='__main__':
    fid.METHODS=('V3_Protection','V3_Combined')
    fid.method_dir=lambda method,seq:P/f'results/region_hybrid_v3/{seq}/{method}'
    sys.argv=['fid','--output-dir',str(P/'metrics/region_hybrid_v3/fid')]
    fid.main()
