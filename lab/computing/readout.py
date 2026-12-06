"""Incremental QR ridge fitting; no normal-equation condition-number squaring."""
import numpy as np
from ..research_learning import predict

class RidgeAccumulator:
    def __init__(self,features,targets):
        self.f=features;self.t=targets;self.count=0;self.mean=np.zeros(features);self.m2=np.zeros(features);self.r=np.zeros((0,1+features+targets))
    def add(self,x,y):
        x=np.atleast_2d(np.asarray(x,float));y=np.atleast_2d(np.asarray(y,float))
        if x.shape[1]!=self.f or y.shape!=(len(x),self.t) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid finite readout rows.')
        size=len(x);mean=x.mean(0);m2=((x-mean)**2).sum(0);delta=mean-self.mean;total=self.count+size
        self.m2+=m2+delta**2*(self.count*size/total);self.mean+=delta*(size/total);self.count=total
        block=np.column_stack([np.ones(len(x)),x,y]);self.r=np.linalg.qr(np.vstack([self.r,block]),mode='r')
    def model(self,ridge=.001):
        if self.count<2 or not np.isfinite(ridge) or not 0<=ridge<=1e6:raise ValueError('At least two rows and finite nonnegative ridge required.')
        scale=np.sqrt(np.maximum(self.m2/self.count,0));scale[scale<1e-12]=1
        transform=np.eye(self.f+1);transform[0,1:]=-self.mean/scale;transform[1:,1:]=np.diag(1/scale)
        design=self.r[:,:self.f+1]@transform;target=self.r[:,self.f+1:];penalty=np.eye(self.f+1);penalty[0,0]=0
        weights=np.linalg.lstsq(np.vstack([design,np.sqrt(ridge)*penalty]),np.vstack([target,np.zeros((self.f+1,self.t))]),rcond=None)[0]
        return dict(mean=self.mean.tolist(),scale=scale.tolist(),weights=weights.tolist(),ridge=ridge)
    def external(self):return dict(features=self.f,targets=self.t,count=self.count,mean=self.mean.tolist(),m2=self.m2.tolist(),r=self.r.tolist())
    @classmethod
    def restore(cls,value):
        obj=cls(value['features'],value['targets']);obj.count=value['count'];obj.mean=np.asarray(value['mean']);obj.m2=np.asarray(value['m2']);obj.r=np.asarray(value['r']).reshape(-1,1+obj.f+obj.t)
        if obj.mean.shape!=(obj.f,) or obj.m2.shape!=(obj.f,) or len(obj.r)>1+obj.f+obj.t or not all(np.isfinite(a).all() for a in (obj.mean,obj.m2,obj.r)):raise ValueError('Invalid incremental readout checkpoint.')
        return obj

class Metrics:
    def __init__(self):self.count=0;self.squared=0.;self.absolute=0.;self.binary=True;self.correct=0
    def add(self,y,p):
        y=np.asarray(y,float);p=np.asarray(p,float)
        if y.shape!=p.shape or not np.isfinite(p).all():raise ValueError('Prediction/target mismatch.')
        self.count+=y.size;self.squared+=float(np.sum((y-p)**2));self.absolute+=float(np.sum(abs(y-p)));self.binary=self.binary and bool(np.isin(y,[0,1]).all());self.correct+=int(np.sum((p>=.5)==y))
    def result(self):
        if not self.count:return None
        r=dict(mse=self.squared/self.count,mae=self.absolute/self.count,scalar_targets=self.count)
        if self.binary:r['binary_accuracy_at_half']=self.correct/self.count
        return r
