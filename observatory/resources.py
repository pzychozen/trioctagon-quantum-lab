"""Execution envelopes are resource policies, never mathematical size claims."""
from dataclasses import dataclass,asdict
from pathlib import Path
import time,shutil,subprocess,json
import psutil

class BudgetError(RuntimeError):pass
@dataclass
class Budget:
    ram_mb:int=2048
    vram_mb:int=2048
    gpu_reserve_mb:int=4096
    disk_mb:int=512
    seconds:float=600.
    authorize_large:bool=False
    def __post_init__(self):
        if any(type(x)is not int or x<16 for x in (self.ram_mb,self.vram_mb,self.disk_mb)) or type(self.gpu_reserve_mb)is not int or self.gpu_reserve_mb<0 or not 0<self.seconds<=86400:raise BudgetError('Invalid explicit resource budget')
    def check(self,estimate,device='CPU',path=None,elapsed=0):
        if elapsed>=self.seconds:raise BudgetError('Elapsed-runtime budget reached')
        available=psutil.virtual_memory().available
        if psutil.Process().memory_info().rss>self.ram_mb*1024**2:raise BudgetError('Measured process RAM exceeds the configured budget (including Python and imported libraries)')
        if estimate['ram_bytes']>min(self.ram_mb*1024**2,available*.7):raise BudgetError('Estimated RAM exceeds configured/available budget')
        if path and estimate.get('disk_bytes',0)>min(self.disk_mb*1024**2,shutil.disk_usage(Path(path).resolve().anchor).free*.8):raise BudgetError('Estimated output exceeds disk budget')
        if device=='GPU':
            import cupy as cp
            free,total=cp.cuda.runtime.memGetInfo();need=estimate['vram_bytes']
            if cp.get_default_memory_pool().total_bytes()>self.vram_mb*1024**2:raise BudgetError('Measured CuPy reserved pool exceeds the configured VRAM budget')
            if need>self.vram_mb*1024**2 or need+self.gpu_reserve_mb*1024**2>free:raise BudgetError('VRAM budget or GPU memory reserve would be violated')
        if not self.authorize_large and (estimate['kernels']>128 or estimate.get('steps',0)>2048):raise BudgetError('Beyond initial execution envelope: explicitly set authorize_large after reviewing estimates')
    def external(self):return asdict(self)

def estimate(nodes,edges,degree,steps=0,recording='summary',stride=8):
    scratch=max(nodes,1)*max(degree,1)*3*16*12+nodes*4096+edges*512
    records=(steps//max(1,stride)+1)*nodes*256 if recording in ('selected','full') else (steps//max(1,stride)+1)*2048
    return dict(kernels=nodes,edges=edges,max_indegree=degree,steps=steps,ram_bytes=scratch+8*1024**2,vram_bytes=scratch+32*1024**2,disk_bytes=records+nodes*8192+edges*1024,quantum_bytes_excluded=True)

def telemetry(device='CPU'):
    result=dict(ram_rss_bytes=psutil.Process().memory_info().rss,ram_available_bytes=psutil.virtual_memory().available)
    if device=='GPU':
        import cupy as cp
        free,total=cp.cuda.runtime.memGetInfo();pool=cp.get_default_memory_pool();result.update(gpu_free_bytes=free,gpu_total_bytes=total,gpu_pool_used_bytes=pool.used_bytes(),gpu_pool_reserved_bytes=pool.total_bytes())
        try:
            line=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=3).strip().splitlines()[0].split(',');result.update(gpu_utilization_percent=float(line[0]),device_total_used_mb=float(line[1]))
        except Exception:result['gpu_utilization_percent']=None
    return result
