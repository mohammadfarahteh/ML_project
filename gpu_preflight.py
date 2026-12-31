"""Full-size GPU execution diagnostic. Random weights; never training results."""
import argparse
import gc
import json
from pathlib import Path
import time
import torch
from torch.nn import functional as F
import core as C
import fast_tts as B
import models
import state as S
import training as T


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-cache',type=Path,required=True,help='Existing cache used only as shape-realistic diagnostic inputs')
    p.add_argument('--out',type=Path,default=Path('gpu-preflight.json'))
    a=p.parse_args();torch.set_num_threads(4);S.seed(7)
    if not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    results=[]
    config=json.loads((a.source_cache/'experiment.json').read_text())['config']
    import hashlib
    tag=hashlib.sha256((S.sha(a.source_cache/'acoustic_best.pt')+json.dumps(config,sort_keys=True)).encode()).hexdigest()[:20]
    manifest=json.loads((a.source_cache/'split.json').read_text())
    ranked=sorted(manifest['partitions']['adaptation'],key=lambda r:
        C.open_archive(r['archive_path']).getinfo(r['wav_name']).file_size,reverse=True)
    sample=ranked[:4]
    items=[torch.load(a.source_cache/'features'/tag/f"{r['speaker_id']}-{r['prompt_id']}.pt",map_location='cuda',weights_only=True) for r in sample]
    def timed(label,operation):
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
        loss=operation();torch.cuda.synchronize()
        result=dict(stage=label,seconds=time.perf_counter()-started,loss=float(loss),
                    peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    diagnostic_only=True,random_model_weights=True)
        results.append(result);print(json.dumps(result),flush=True)
    detector=models.Detector(512,'table').cuda().train()
    optimizer=torch.optim.Adam(detector.parameters(),lr=1e-3)
    def baseline():
        optimizer.zero_grad(set_to_none=True)
        predictions=models.detector_batch(detector,[x[0] for x in items],
            [C.encode_text(x['sentence']).cuda() for x in sample])
        loss=torch.stack([C.ctc_phoneme_loss(x,C.phonemes_to_ids(r['spoken'],'cuda')) for x,r in zip(predictions,sample)]).mean()
        loss.backward();optimizer.step();return loss.item()
    timed('baseline_microbatch_4_width_512',baseline)
    tts=B.freeze_for_input_gradients(C.Reconstructor(512).cuda())
    def sequential():
        optimizer.zero_grad(set_to_none=True)
        predictions=models.detector_batch(detector,[x[0] for x in items],[C.encode_text(x['sentence']).cuda() for x in sample])
        losses=[]
        for prediction,row,(_,voice,mel) in zip(predictions,sample,items):
            losses.append(.8*C.ctc_phoneme_loss(prediction,C.phonemes_to_ids(row['spoken'],'cuda'))+
                          .2*B.loss(tts,[(C.extract_phoneme_sequence(prediction),voice,mel)]))
        loss=torch.stack(losses).mean();loss.backward();optimizer.step();return loss.item()
    timed('sequential_microbatch_4_width_512',sequential)
    del detector,tts,optimizer,items;gc.collect();torch.cuda.empty_cache()
    from transformers import Wav2Vec2Config
    model=models.Acoustic(config=Wav2Vec2Config().to_dict()).cuda().train();model.net.gradient_checkpointing_enable()
    optimizer=torch.optim.Adam([dict(params=[x for x in model.net.parameters() if x.requires_grad],lr=1e-5),
                                dict(params=model.head.parameters(),lr=3e-4)])
    rows=[C.Utterance(**r) for r in ranked[:16]]
    def acoustic():
        optimizer.zero_grad(set_to_none=True)
        loss,_=T.acoustic_batch(model,rows,torch.device('cuda'),True)
        loss.backward();optimizer.step();return loss.item()
    timed('acoustic_actual_batch_16_base_12_layers',acoustic)
    S.write(a.out,dict(gpu=torch.cuda.get_device_name(0),results=results,
        limitation='One batch per stage, random weights, existing inputs: verifies execution and sampled memory, not model quality, all sequence lengths, or epoch runtime.'))


if __name__=='__main__':main()
