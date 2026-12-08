"""Persistent TF1 inference using the original TecoGAN graph and five-frame warmup.

Run with the legacy tecogan Python. State is reset between unrelated clips.
No TensorFlow2 conversion or network approximation is used.
"""
import os as _release_os
from pathlib import Path
import os,sys,json,time,argparse,types
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'third_party/TecoGAN'))
import tensorflow as tf
tf.logging.set_verbosity(tf.logging.ERROR)
import numpy as np,cv2
from lib.frvsr import generator_F,fnet
from lib.ops import deprocess,upscale_four
D=Path(_release_os.environ.get('VSR_DATA_ROOT',str(P.parent/'project1_video_sr')));OUT=P/'metrics/hpc_samples';CACHE=P/'results/hpc_samples/cache'
def save(path,array):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,images=array)
    temp.replace(path)
class Engine:
    def __init__(self,h,w):
        self.graph=tf.Graph()
        with self.graph.as_default():
            tf.set_random_seed(1234);shape=[1,h,w,3];high=[1,h*4,w*4,3]
            self.x=tf.placeholder(tf.float32,shape=shape,name='inputs_raw')
            pi=tf.Variable(tf.zeros(shape),trainable=False,name='pre_inputs')
            pg=tf.Variable(tf.zeros(high),trainable=False,name='pre_gen')
            pw=tf.Variable(tf.zeros(high),trainable=False,name='pre_warp')
            all_inputs=tf.concat((self.x,tf.space_to_depth(pw,4)),axis=-1)
            with tf.variable_scope('generator'):
                generated=generator_F(all_inputs,3,reuse=False,FLAGS=types.SimpleNamespace(num_resblock=16))
                with tf.control_dependencies([tf.assign(pi,self.x)]):self.output=tf.assign(pg,deprocess(generated))
            with tf.variable_scope('fnet'):
                low=fnet(tf.concat((pi,self.x),axis=-1),reuse=False)
                low=tf.pad(low,tf.constant([[0,0],[0,h-h//8*8],[0,w-w//8*8],[0,0]]),'SYMMETRIC')
                flow=upscale_four(low*4.);flow.set_shape(high[:-1]+[2])
            self.before=tf.assign(pw,tf.contrib.image.dense_image_warp(pg,flow))
            variables=tf.get_collection(tf.GraphKeys.MODEL_VARIABLES,scope='generator')+tf.get_collection(tf.GraphKeys.MODEL_VARIABLES,scope='fnet')
            saver=tf.train.Saver(variables)
            self.reset=tf.group(tf.assign(pi,tf.zeros(shape)),tf.assign(pg,tf.zeros(high)),tf.assign(pw,tf.zeros(high)))
            self.session=tf.Session(config=tf.ConfigProto(intra_op_parallelism_threads=4,inter_op_parallelism_threads=1))
            self.session.run(tf.global_variables_initializer());self.session.run(tf.local_variables_initializer())
            saver.restore(self.session,str(P/'third_party/TecoGAN/model/TecoGAN'))
    def infer(self,paths):
        frames=[cv2.imread(str(p),cv2.IMREAD_COLOR)[:,:,::-1].astype(np.float32)/255 for p in paths]
        self.session.run(self.reset);outputs=[]
        # Exactly lib/dataloader.py: frames[5:0:-1] followed by all real frames.
        for i,im in enumerate(frames[5:0:-1]+frames):
            feed={self.x:im[None]}
            if i:self.session.run(self.before,feed_dict=feed)
            result=self.session.run(self.output,feed_dict=feed)
            if i>=5:outputs.append(np.clip(result[0]*255.,0,255).astype(np.uint8))
        return np.stack(outputs)
def reused(c):
    if c['dataset']=='REDS-sample':return P/f"results/tecogan/REDS_{c['clip']}"
    return P/'results/lr_consistency_v5/vimeo'/c['clip'].replace('/','_')/'tecogan/clip'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',default='both');parser.add_argument('--limit',type=int);parser.add_argument('--no-reuse',action='store_true');a=parser.parse_args()
    clips=json.loads((OUT/'dataset_manifest.json').read_text(encoding='utf-8'))['clips']
    clips=[c for c in clips if a.dataset=='both' or c['dataset']==a.dataset]
    if a.limit:clips=clips[:a.limit]
    engines={};start=time.time()
    for index,c in enumerate(clips):
        path=CACHE/c['dataset']/'TecoGAN'/(c['clip'].replace('/','_')+'.npz')
        if not path.is_file():
            folder=reused(c);files=sorted(folder.glob('output_*.png'))
            if files and len(files)==len(c['lr']) and not a.no_reuse:
                output=np.stack([cv2.imread(str(f))[:,:,::-1] for f in files]);origin=str(folder)
            else:
                paths=[D/p for p in c['lr']];first=cv2.imread(str(paths[0]));h,w=first.shape[:2]
                if (h,w) not in engines:engines[h,w]=Engine(h,w)
                output=engines[h,w].infer(paths);origin='persistent original TF1 graph'
            assert len(output)==len(c['lr']);save(path,output)
            path.with_suffix('.json').write_text(json.dumps({'origin':origin,'frames':len(output),'reset_per_clip':True,'warmup_indices':[5,4,3,2,1],'checkpoint':'third_party/TecoGAN/model/TecoGAN'}),encoding='utf-8')
        state={'state':'running','dataset':c['dataset'],'clip':c['clip'],'completed':index+1,'total':len(clips),'elapsed_seconds':time.time()-start}
        (OUT/'tecogan_progress.json').write_text(json.dumps(state),encoding='utf-8')
        if index%25==0 or c['dataset']=='REDS-sample':print(json.dumps(state),flush=True)
    (OUT/'tecogan_progress.json').write_text(json.dumps({**state,'state':'complete'}),encoding='utf-8')
if __name__=='__main__':main()
