import os as _release_os
from env import *
import hashlib,collections
def main():
    clips=load_manifest()['clips'];paths={g:[str(DATA/p) for c in clips if c['group']==g for p in c['gt']] for g in ['train','validation','REDS','Vimeo']};hashes={}
    for group in paths:
        hs={}
        for filename in paths[group]:
            value=hashlib.sha256(Path(filename).read_bytes()).hexdigest();hs.setdefault(value,[]).append(filename)
        hashes[group]=hs;print('GT SHA256 audited',group,len(paths[group]),len(hs),flush=True)
    overlap={}
    for x,y in [('train','validation'),('train','REDS'),('train','Vimeo'),('validation','REDS'),('validation','Vimeo')]:
        common=set(hashes[x])&set(hashes[y]);overlap[x+' vs '+y]={'identical_PNG_contents':len(common),'examples':[{'a':hashes[x][k][0],'b':hashes[y][k][0]} for k in sorted(common)[:3]]}
    write_json(ROOT/'reports/data_audit.json',{'GT_files':{g:len(p) for g,p in paths.items()},'SHA256_overlap':overlap,'limits':'Only identical PNG byte contents are checked. This cannot rule out transformed near-duplicates or overlap in official frozen-model pretraining.'})
    assert all(x['identical_PNG_contents']==0 for x in overlap.values()),'Exact GT duplicates across splits must be resolved before final reporting'
if __name__=='__main__':main()
