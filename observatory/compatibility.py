"""Read existing QK29 JSON without rewriting it or discarding continuation state."""
import copy
import numpy as np
from native_lab.network import NativeNetwork
from .architecture import wrap
from .engine import BatchEngine

def legacy_continuation(data,device='CPU',budget=None):
 if data.get('schema')=='trioctagon-native-experiment':data=data['checkpoint']
 old=NativeNetwork.restore(data);obj=BatchEngine([wrap(old.doc)],device,budget);obj.native=[old.nodes[key] for _,key in obj.ids];obj._load_native_states();obj.tick=old.tick;obj.wire_bits=old.wire_bits;obj.execution_seconds=old.execution_seconds;obj.observation_seconds=old.observation_seconds
 routes=np.zeros((obj.n,2),int)
 for i,(_,key) in enumerate(obj.ids):
  for j,cap in enumerate(('top','bottom')):routes[i,j]=int(old.routing[key].get(cap,cap+'.g0')[-1])
 obj.routing=obj.arr(routes);obj.previous_omega=obj.omega.copy();obj.older_omega=obj.omega.copy();return obj
