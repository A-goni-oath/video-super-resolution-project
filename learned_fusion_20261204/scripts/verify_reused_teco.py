import os as _release_os
from teco_cache import *
def main():
    rows=[]
    for group,ident in [('REDS','000'),('Vimeo','00001/0266')]:
        c=next(c for c in load_manifest()['clips'] if c['group']==group and c['id']==ident)
        frames=[read(p) for p in c['lr'][:7]];h,w=frames[0].shape[:2];out=np.empty((len(frames),4*h,4*w,3),np.uint8)
        engine=Engine(h,w,2);engine.infer(frames,out);engine.session.close();files=sorted(old_folder(c).glob('output_*.png'))[:len(frames)];assert len(files)==len(frames)
        old=np.stack([cv2.imread(str(f))[:,:,::-1] for f in files])
        diff=np.abs(out.astype(np.int16)-old.astype(np.int16));r={'clip':key(c),'frames':len(frames),'maximum_uint8_difference':int(diff.max()),'mean_uint8_difference':float(diff.mean()),'fraction_gt1':float((diff>1).mean())};rows.append(r);print(json.dumps(r),flush=True)
        assert diff.max()<=2 and (diff>1).mean()<1e-5,'Reused predictions differ from the checked frozen inference graph'
    write_json(ROOT/'reports/reused_teco_verified.json',rows)
if __name__=='__main__':main()
