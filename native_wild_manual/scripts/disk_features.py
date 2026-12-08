"""File-backed FP32 propagation cache. No temporal/spatial splitting or quantization."""
import os as _release_os
from pathlib import Path
import types
import numpy as np
import torch

class DiskFeatures:
    def __init__(self,path,capacity):
        self.path=Path(path);self.capacity=capacity;self.array=None;self.order=[]
    def __len__(self):return len(self.order)
    def append(self,value):
        if self.array is None:
            assert value.dtype==torch.float32
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self.array=np.lib.format.open_memmap(self.path,mode='w+',dtype=np.float32,shape=(self.capacity,*value.shape))
        index=len(self.order)
        assert index<self.capacity
        torch.from_numpy(self.array[index]).copy_(value.detach(),non_blocking=False)
        self.order.append(index)
        if len(self.order)%10==0 or len(self.order)==self.capacity:
            print('Disk feature cache:',self.path.stem,len(self.order),'/',self.capacity,flush=True)
    def __getitem__(self,index):
        if isinstance(index,slice):
            view=object.__new__(DiskFeatures)
            view.path=self.path;view.capacity=self.capacity;view.array=self.array;view.order=self.order[index]
            return view
        return torch.from_numpy(self.array[self.order[index]])
    def __setitem__(self,index,value):
        dest=torch.from_numpy(self.array[self.order[index]])
        if value.device.type=='cpu' and value.data_ptr()==dest.data_ptr():return
        dest.copy_(value.detach(),non_blocking=False)
    def pop(self,index=0):
        location=self.order.pop(index)
        return torch.from_numpy(self.array[location])

def enable_disk_features(net,folder):
    original=net.propagate;stores=[]
    def propagate(this,feats,flows,module_name):
        if not this.cpu_cache:return original(feats,flows,module_name)
        store=DiskFeatures(Path(folder)/(module_name+'.npy'),len(feats['spatial']))
        stores.append(store);feats[module_name]=store
        result=original(feats,flows,module_name)
        store.array.flush()
        return result
    net.propagate=types.MethodType(propagate,net)
    net._native_disk_stores=stores
