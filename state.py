"""Atomic, portable, validated experiment state."""
import hashlib
import json
import math
import random
from pathlib import Path
import numpy as np
import torch


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(value,temp);temp.replace(path)


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)


def rng():
    numpy_state=np.random.get_state()
    return dict(python=random.getstate(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy=dict(generator=numpy_state[0],keys=numpy_state[1].tolist(),
                           position=numpy_state[2],has_gauss=numpy_state[3],cached_gaussian=numpy_state[4]))


def restore(value):
    random.setstate(value['python']);torch.set_rng_state(value['torch'].cpu())
    numpy_state=value['numpy']
    np.random.set_state((numpy_state['generator'],np.array(numpy_state['keys'],dtype=np.uint32),
                         numpy_state['position'],numpy_state['has_gauss'],numpy_state['cached_gaussian']))
    if value['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in value['cuda']])


def load(path,config,device='cpu'):
    value=torch.load(path,map_location=device,weights_only=True)
    if value['config']!=config:raise ValueError(f'Incompatible checkpoint: {path}. Use its original configuration.')
    return value


def log(folder,stage,**values):
    entry=dict(stage=stage,**values)
    line=json.dumps(entry,allow_nan=False);print(line,flush=True)
    with (Path(folder)/'history.jsonl').open('a',encoding='utf-8') as output:output.write(line+'\n')


def chunks(values,size):
    for start in range(0,len(values),size):yield values[start:start+size]


def lock(folder):
    handle=(Path(folder)/'writer.lock').open('a+b');handle.seek(0,2)
    if not handle.tell():handle.write(b'1');handle.flush()
    handle.seek(0)
    import os
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle
