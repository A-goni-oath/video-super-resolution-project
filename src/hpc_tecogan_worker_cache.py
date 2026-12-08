"""Small NumPy-only cache helper usable by both Python environments."""
import os as _release_os
import json
import numpy as np
def save_cache(path,images,indices,origin):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,images=images,indices=np.array(indices,dtype=np.int32))
    tmp.replace(path)
    path.with_suffix('.json').write_text(json.dumps({'origin':origin,'indices':indices,'shape':list(images.shape)}),encoding='utf-8')
