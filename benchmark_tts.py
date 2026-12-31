"""Diagnostic of full-size TTS batches on existing cached real recordings."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from torch.nn import functional as F
import core as C
import fast_tts as B
import state as S


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-cache',type=Path,required=True)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--checkpoint-frames',type=int,default=64)
    p.add_argument('--updates',type=int,default=3)
    p.add_argument('--selection',choices=['longest','random'],default='longest')
    p.add_argument('--out',type=Path,default=Path('tts-full-batch-benchmark.json'))
    a=p.parse_args();torch.set_num_threads(4);S.seed(7)
    config=json.loads((a.source_cache/'experiment.json').read_text())['config']
    tag=hashlib.sha256((S.sha(a.source_cache/'acoustic_best.pt')+json.dumps(config,sort_keys=True)).encode()).hexdigest()[:20]
    manifest=json.loads((a.source_cache/'split.json').read_text())
    if a.selection=='longest':
        rows=sorted(manifest['partitions']['adaptation'],key=lambda r:
            C.open_archive(r['archive_path']).getinfo(r['wav_name']).file_size,reverse=True)[:a.batch]
    else:
        import random
        rows=random.sample(manifest['partitions']['adaptation'],a.batch)
    items=[]
    for row in rows:
        _,voice,mel=torch.load(a.source_cache/'features'/tag/f"{row['speaker_id']}-{row['prompt_id']}.pt",map_location='cuda',weights_only=True)
        phones=F.one_hot(C.phonemes_to_ids(row['spoken'],'cuda'),42).float();items.append((phones,voice,mel))
    model=C.Reconstructor(512).cuda().train();model.decoder_checkpoint_frames=a.checkpoint_frames
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3);times=[]
    torch.cuda.reset_peak_memory_stats()
    for update in range(a.updates):
        optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();started=time.perf_counter()
        loss=B.loss(model,items);loss.backward();optimizer.step();torch.cuda.synchronize()
        elapsed=time.perf_counter()-started;times.append(elapsed)
        print(json.dumps(dict(update=update+1,seconds=elapsed,loss=loss.item())),flush=True)
    result=dict(batch=a.batch,activation_checkpoint_frames=a.checkpoint_frames,
        longest_mel_frames=max(len(x[2]) for x in items),seconds=times,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        diagnostic_only=True,random_weights=True,selection=a.selection,
        limitation='No trained checkpoint or scientific score is produced; these timings are not a full-dataset runtime.')
    S.write(a.out,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
