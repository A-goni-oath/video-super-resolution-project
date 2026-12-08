import os as _release_os
from env import *
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,str(PROJECT/'third_party/TecoGAN'))
import argparse,types,time
import tensorflow as tf
tf.logging.set_verbosity(tf.logging.ERROR)
import cv2,numpy as np
from lib.frvsr import generator_F,fnet
from lib.ops import deprocess,upscale_four
class Engine:
    def __init__(self,h,w,threads=4):
        self.graph=tf.Graph()
        with self.graph.as_default():
            tf.set_random_seed(1234);shape=[1,h,w,3];high=[1,h*4,w*4,3]
            self.x=tf.placeholder(tf.float32,shape=shape,name='inputs_raw')
            pi=tf.Variable(tf.zeros(shape),trainable=False,name='pre_inputs');pg=tf.Variable(tf.zeros(high),trainable=False,name='pre_gen');pw=tf.Variable(tf.zeros(high),trainable=False,name='pre_warp')
            inp=tf.concat((self.x,tf.space_to_depth(pw,4)),axis=-1)
            with tf.variable_scope('generator'):
                output=generator_F(inp,3,reuse=False,FLAGS=types.SimpleNamespace(num_resblock=16))
                with tf.control_dependencies([tf.assign(pi,self.x)]):self.output=tf.assign(pg,deprocess(output))
            with tf.variable_scope('fnet'):
                low=fnet(tf.concat((pi,self.x),axis=-1),reuse=False)
                low=tf.pad(low,tf.constant([[0,0],[0,h-h//8*8],[0,w-w//8*8],[0,0]]),'SYMMETRIC');flow=upscale_four(low*4.);flow.set_shape(high[:-1]+[2])
            self.before=tf.assign(pw,tf.contrib.image.dense_image_warp(pg,flow))
            variables=tf.get_collection(tf.GraphKeys.MODEL_VARIABLES,scope='generator')+tf.get_collection(tf.GraphKeys.MODEL_VARIABLES,scope='fnet');saver=tf.train.Saver(variables)
            self.reset=tf.group(tf.assign(pi,tf.zeros(shape)),tf.assign(pg,tf.zeros(high)),tf.assign(pw,tf.zeros(high)))
            self.session=tf.Session(config=tf.ConfigProto(intra_op_parallelism_threads=threads,inter_op_parallelism_threads=1,device_count={'GPU':0}))
            self.session.run(tf.global_variables_initializer());self.session.run(tf.local_variables_initializer());saver.restore(self.session,str(PROJECT/'third_party/TecoGAN/model/TecoGAN'))
    def infer(self,frames,out):
        self.session.run(self.reset)
        for i,image in enumerate(frames[5:0:-1]+frames):
            feed={self.x:(image.astype(np.float32)/255)[None]}
            if i:self.session.run(self.before,feed_dict=feed)
            result=self.session.run(self.output,feed_dict=feed)
            if i>=5:out[i-5]=np.clip(result[0]*255,0,255).astype(np.uint8)
def read(path):
    a=cv2.imread(str(DATA/path));assert a is not None;return a[:,:,::-1].copy()
def old_folder(c):
    if c['group']=='REDS':return PROJECT/'results/tecogan'/('REDS_'+c['id'])
    if c['group']=='Vimeo':return PROJECT/'results/lr_consistency_v5/vimeo'/c['id'].replace('/','_')/'tecogan/clip'
    if c['group']=='Wild-stock':return PROJECT/'results/wild_video/tecogan/wild_01'
    if c['group']=='Wild-self':return PROJECT/'archives/wild_video_replaced_20261121_1245/results_wild_video/tecogan/wild_01'
    return None
def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['validation','train','REDS','Vimeo','Wild-self','Wild-stock']);p.add_argument('--limit',type=int);p.add_argument('--threads',type=int,default=4);p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    clips=[c for c in load_manifest()['clips'] if c['group'] in a.groups]
    if a.limit:clips=clips[:a.limit]
    clips=[c for i,c in enumerate(clips) if i%a.shards==a.shard]
    progress=('teco_train_s' if 'train' in a.groups else 'teco_test_s')+str(a.shard)+'of'+str(a.shards)+'_progress.json'
    engines={};start=time.time()
    for i,c in enumerate(clips):
        path=branch_file(c,'G');path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            old=old_folder(c);files=sorted(old.glob('output_*.png')) if old else []
            lr=[read(f) for f in c['lr']];h,w=lr[0].shape[:2];tmp=path.with_name(path.stem+'.partial.npy');out=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(lr),h*4,w*4,3))
            if len(files)==len(lr):
                for j,f in enumerate(files):out[j]=cv2.imread(str(f))[:,:,::-1]
                origin=str(old)
            else:
                if (h,w) not in engines:engines[h,w]=Engine(h,w,a.threads)
                engines[h,w].infer(lr,out);origin='original frozen TF1 graph, state reset per clip'
            out.flush();del out;tmp.replace(path)
            write_json(path.with_suffix('.json'),{'source':origin,'frames':len(lr),'warmup_indices':[5,4,3,2,1],'CPU_threads':a.threads})
        state={'stage':'teco_cache','clip':key(c),'completed':i+1,'total':len(clips),'seconds':time.time()-start};write_json(ROOT/progress,state)
        if i%25==0 or c['group']!='Vimeo':print(json.dumps(state),flush=True)
if __name__=='__main__':main()
