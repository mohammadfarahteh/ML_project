"""Full-data stages with checkpoint-safe pauses and explicit recipe provenance."""
import json
import math
from pathlib import Path
import random
import shutil
import time
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import core as C
import data as D
import evaluation as E
import fast_tts as B
import metrics as M
import models
import state as S
from reference_augmentation import TimeDomainSpecAugment

_AUGMENT=TimeDomainSpecAugment(sample_rate=16000,speeds=[95,100,105])


class Paused(Exception):pass


def require_tts_schedule(source,allow_partial):
    if not source['complete'] and not allow_partial:
        raise ValueError('This TTS snapshot is partial. Use --allow-partial-tts to label the deviation, or preserve this run and create a separate full-schedule experiment.')


def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


def budget(args):
    args.completed_this_process+=1
    return args.max_updates and args.completed_this_process>=args.max_updates


def settings(args,manifest):
    code={name:S.sha(Path(__file__).parent/name) for name in
          ['core.py','models.py','training.py','data.py','fast_tts.py','metrics.py','evaluation.py','state.py','reference_augmentation.py']}
    return dict(format=3,code=code,split=manifest['fingerprint'],condition=args.condition,
                seed=7,smoke=args.smoke,profile=args.profile,width=args.width,
                acoustic_source='facebook/wav2vec2-base',acoustic_epochs=args.acoustic_epochs,
                acoustic_effective_batch=args.acoustic_batch,acoustic_microbatch=args.acoustic_microbatch,
                acoustic_backbone_lr=1e-5,acoustic_head_lr=3e-4,freeze_conv=True,
                acoustic_output_norm='entire actual microbatch tensor, following pinned reference wrapper',
                augmentation='pinned SpeechBrain TimeDomainSpecAugment: speed [95,100,105], 0-3 frequency drops, 0-5 chunks of 1000-2000 samples',
                detector_effective_batch=args.detector_batch,detector_microbatch=args.detector_microbatch,
                detector_lr=1e-3,detector_max_epochs=args.detector_epochs,
                tts_effective_batch=args.tts_batch,tts_microbatch=args.tts_microbatch,tts_updates=args.tts_steps,
                tts_activation_checkpoint_frames=args.tts_checkpoint_frames,
                tts_lr_start=1e-3,tts_lr_end=1e-5,alpha=.2,stop_weight=1.0,
                precision='float32',loss_reduction='mean per utterance, then batch mean',
                actual_batch_norm='masked valid frames across each microbatch',
                exact_author_reproduction=False)


def checkpoint(path,config,model,optimizer,epoch,position,order,best,complete=False,**extra):
    S.save(path,dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),
        epoch=epoch,position=position,order=order,best=best,complete=complete,rng=S.rng(),**extra))


def safe_pause(args,path,config,model,optimizer,epoch,position,order,best,**extra):
    checkpoint(path,config,model,optimizer,epoch,position,order,best,**extra)
    S.log(args.folder,'paused',checkpoint=str(Path(path).relative_to(args.folder)),epoch=epoch,position=position)
    raise Paused('Paused after a completed optimizer update; rerun the same command to resume.')


def initialize_source(args):
    folder=args.weights/'wav2vec2-base'
    identity=folder/'initialization.json'
    if identity.exists():
        metadata=json.loads(identity.read_text())
        if metadata['repository']!='facebook/wav2vec2-base':raise ValueError('Wrong acoustic initialization')
        if S.sha(folder/metadata['weights_file'])!=metadata['weights_sha256']:raise ValueError('Initialization bytes changed')
        return folder,metadata
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi().model_info('facebook/wav2vec2-base')
    names={x.rfilename for x in info.siblings}
    weight='model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin'
    snapshot_download('facebook/wav2vec2-base',revision=info.sha,local_dir=folder,
                      allow_patterns=['config.json',weight])
    metadata=dict(repository='facebook/wav2vec2-base',revision=info.sha,weights_file=weight,
                  weights_sha256=S.sha(folder/weight),basis='reference [27] public supervised recipe',
                  exact_reconstruction_paper_initializer_verified=False)
    S.write(identity,metadata)
    return folder,metadata


def make_acoustic(args,saved=None):
    if saved is not None:return models.Acoustic(config=saved['architecture'])
    if args.smoke:
        from transformers import Wav2Vec2Config
        cfg=Wav2Vec2Config(hidden_size=768,num_hidden_layers=1,num_attention_heads=12,
            intermediate_size=64,conv_dim=(8,8,8,8,8,8,8),
            conv_kernel=(10,3,3,3,3,2,2),conv_stride=(5,2,2,2,2,2,2),
            num_conv_pos_embeddings=16,apply_spec_augment=False)
        return models.Acoustic(config=cfg.to_dict())
    source,metadata=initialize_source(args)
    S.write(args.folder/'acoustic-initialization.json',metadata)
    return models.Acoustic(source=str(source))


def acoustic_batch(model,rows,device,augment):
    waves=[C.load_waveform(row) for row in rows]
    lengths=torch.tensor([len(x) for x in waves],device=device)
    padded=pad_sequence(waves,batch_first=True).to(device)
    if augment:
        relative=lengths/padded.shape[1]
        padded=_AUGMENT(padded,relative)
        lengths=(relative*padded.shape[1]).long()
    logits=model(padded)
    frame_lengths=model.net._get_feat_extract_output_lengths(lengths)
    losses=[]
    for i,row in enumerate(rows):
        losses.append(C.ctc_phoneme_loss(logits[i,:int(frame_lengths[i])],C.phonemes_to_ids(row.spoken,device)))
    return torch.stack(losses).mean(),[logits[i,:int(n)] for i,n in enumerate(frame_lengths)]


@torch.no_grad()
def acoustic_validation(model,rows,args):
    model.eval();loss=0.;count=Counter();empty=0
    for group in S.chunks(rows,args.acoustic_microbatch):
        value,logits=acoustic_batch(model,group,args.device,False);loss+=value.item()*len(group)
        for row,prediction in zip(group,logits):
            hypothesis=C.decode_phonemes(prediction);empty+=not hypothesis
            count.update(M.counts(row.canonical,row.spoken,hypothesis))
    return loss/len(rows),M.scores(count)['PER'],empty/len(rows)


def acoustic(args,rows,config):
    S.seed(7);path=args.folder/'acoustic_last.pt'
    saved=S.load(path,config) if path.exists() else None
    if saved is not None and saved['complete']:return
    model=make_acoustic(args,saved).to(args.device)
    model.net.gradient_checkpointing_enable()
    optimizer=torch.optim.Adam([dict(params=[p for p in model.net.parameters() if p.requires_grad],lr=1e-5),
                                dict(params=model.head.parameters(),lr=3e-4)])
    epoch=position=0;best=math.inf;order=[]
    if saved:
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        epoch,position,best,order=saved['epoch'],saved['position'],saved['best'],saved['order'];S.restore(saved['rng'])
    architecture=model.net.config.to_dict()
    # All L2 recordings have the same PCM format; ZIP uncompressed sizes provide
    # a deterministic duration ordering without caching decoded audio in RAM.
    sorted_order=sorted(range(len(rows['adaptation'])),key=lambda i:
        C.open_archive(rows['adaptation'][i].archive_path).getinfo(rows['adaptation'][i].wav_name).file_size)
    while epoch<args.acoustic_epochs:
        model.train()
        if not order:order=sorted_order.copy()
        groups=list(S.chunks(order,args.acoustic_batch))
        for index in range(position,len(groups)):
            synchronize(args.device);started=time.perf_counter();optimizer.zero_grad(set_to_none=True);value=0.
            group=[rows['adaptation'][i] for i in groups[index]]
            for small in S.chunks(group,args.acoustic_microbatch):
                loss,_=acoustic_batch(model,small,args.device,not args.smoke)
                if not torch.isfinite(loss):raise ValueError('Nonfinite acoustic loss')
                weight=len(small)/len(group);(loss*weight).backward();value+=loss.item()*weight
            optimizer.step();synchronize(args.device);position=index+1
            S.log(args.folder,'acoustic-progress',epoch=epoch+1,batch=position,batches=len(groups),
                  loss=value,seconds=time.perf_counter()-started)
            pause=budget(args) or (args.folder.parent/'STOP_AFTER_CHECKPOINT').exists()
            if pause:safe_pause(args,path,config,model,optimizer,epoch,position,order,best,architecture=architecture)
            if position==1 or position%args.checkpoint_every==0:
                checkpoint(path,config,model,optimizer,epoch,position,order,best,architecture=architecture)
        val,per,empty=acoustic_validation(model,rows['validation'],args)
        if per is not None and per<best:
            best=per;S.save(args.folder/'acoustic_best.pt',dict(config=config,model=model.state_dict(),
                architecture=architecture,validation_PER=per,epoch=epoch+1))
        epoch+=1;position=0;order=[]
        S.log(args.folder,'acoustic',epoch=epoch,validation_loss=val,validation_PER=per,empty_prediction_fraction=empty)
        checkpoint(path,config,model,optimizer,epoch,position,order,best,epoch>=args.acoustic_epochs,architecture=architecture)
    del model,optimizer
    if args.device.type=='cuda':torch.cuda.empty_cache()


def load_features(args,config):
    best=args.folder/'acoustic_best.pt'
    if not best.exists():raise ValueError('Complete acoustic adaptation before caching features')
    tag=S.identity(dict(acoustic=S.sha(best),config=config,speaker='random-smoke' if args.smoke else S.sha(args.speaker)))[:24]
    folder=(args.cache_root/args.condition/tag if args.cache_root is not None else args.folder/'features'/tag)
    marker=args.folder/'cache.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        if previous['tag']!=tag or previous['config']!=config:
            raise ValueError('Cached feature identity changed; do not mix this cache with existing training checkpoints')
    def path(row):return folder/(D.key(row)+'.pt')
    def load(row):
        if not path(row).exists():raise FileNotFoundError('Feature cache missing: '+str(path(row)))
        return torch.load(path(row),map_location=args.device,weights_only=True)
    return folder,path,load


def cache(args,rows,config):
    stage=S.load(args.folder/'acoustic_last.pt',config)
    if not stage['complete']:raise ValueError('Acoustic stage unfinished; refusing to freeze intermediate features')
    saved=S.load(args.folder/'acoustic_best.pt',config)
    model=make_acoustic(args,saved).to(args.device);model.load_state_dict(saved['model']);model.eval()
    speaker=C.SpeakerEncoder().to(args.device)
    if not args.smoke:
        weights=torch.load(args.speaker,map_location='cpu',weights_only=True)
        weights=weights.get('model_state',weights)
        speaker.load_state_dict({k:weights[k] for k in speaker.state_dict()},strict=True)
    speaker.eval();folder,path,_=load_features(args,config);folder.mkdir(parents=True,exist_ok=True)
    all_rows=rows['train']+rows['validation']+rows['test']
    with torch.no_grad():
        for i,row in enumerate(all_rows):
            if path(row).exists():continue
            wave=C.load_waveform(row)
            features=model.features(wave[None].to(args.device))[0].cpu()
            voice=speaker(C.compute_mel_spectrogram(wave,40).to(args.device)).cpu()
            S.save(path(row),(features,voice,C.compute_mel_spectrogram(wave,80)))
            if i==0 or (i+1)%100==0:S.log(args.folder,'cache',record=i+1,total=len(all_rows))
    S.write(args.folder/'cache.json',dict(config=config,tag=folder.name,records=len(all_rows)))
    del model,speaker
    if args.device.type=='cuda':torch.cuda.empty_cache()


def tts(args,rows,config):
    _,_,features=load_features(args,config);S.seed(7)
    model=C.Reconstructor(args.width).to(args.device)
    model.decoder_checkpoint_frames=getattr(args,'tts_checkpoint_frames',0)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,.01**(1/max(1,args.tts_steps-1)))
    path=args.folder/'tts_last.pt';start=0
    if path.exists():
        saved=S.load(path,config,args.device)
        if saved['complete']:return
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);start=saved['next'];S.restore(saved['rng'])
    for index in range(start,args.tts_steps):
        model.train();chosen=random.sample(rows['adaptation'],min(args.tts_batch,len(rows['adaptation'])))
        items=[];started=time.perf_counter()
        for row in chosen:
            _,voice,target=features(row)
            phones=F.one_hot(C.phonemes_to_ids(row.spoken,args.device),42).float();items.append((phones,voice,target))
        items.sort(key=lambda x:len(x[2]));optimizer.zero_grad(set_to_none=True);value=0.
        for group in S.chunks(items,args.tts_microbatch):
            loss=B.loss(model,group)
            if not torch.isfinite(loss):raise ValueError('Nonfinite TTS loss')
            weight=len(group)/len(items);(loss*weight).backward();value+=loss.item()*weight
        optimizer.step()
        if index+1<args.tts_steps:scheduler.step()
        synchronize(args.device)
        S.log(args.folder,'tts',step=index+1,total_steps=args.tts_steps,loss=value,seconds=time.perf_counter()-started)
        pause=budget(args) or (args.folder.parent/'STOP_AFTER_CHECKPOINT').exists()
        if pause or index==start or (index+1)%args.checkpoint_every==0 or index+1==args.tts_steps:
            S.save(path,dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                next=index+1,complete=index+1==args.tts_steps,rng=S.rng()))
        if pause:raise Paused('TTS checkpoint saved; resume with the same command.')
    del model,optimizer
    if args.device.type=='cuda':torch.cuda.empty_cache()


def detector(args,rows,config,system):
    _,_,features=load_features(args,config);S.seed(7)
    folder=args.folder/system;folder.mkdir(exist_ok=True)
    tts_model=None;local=dict(config,system=system)
    if system=='multi-task':
        frozen=folder/'tts_frozen.pt'
        if not frozen.exists():
            source=S.load(args.folder/'tts_last.pt',config)
            require_tts_schedule(source,args.allow_partial_tts)
            S.save(frozen,dict(config=config,model=source['model'],next=source['next'],complete=source['complete']))
        source=S.load(frozen,config)
        require_tts_schedule(source,args.allow_partial_tts)
        local.update(frozen_tts_sha256=S.sha(frozen),completed_tts_updates=source['next'],full_tts_schedule=source['complete'])
        tts_model=B.freeze_for_input_gradients(C.Reconstructor(args.width).to(args.device))
        tts_model.load_state_dict(source['model']);del source
    # The TTS constructor consumes RNG; reseed immediately before detector init.
    S.seed(7);model=models.Detector(args.width,args.profile).to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    path=folder/'last.pt';epoch=position=0;order=[];best=math.inf;previous_val=None
    if path.exists():
        saved=S.load(path,local,args.device)
        if saved['complete']:
            best_saved=S.load(folder/'best.pt',local,args.device);model.load_state_dict(best_saved['model'])
            E.evaluate(model,rows['test'],features,args.device,folder,args.smoke,args.condition);return
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);S.restore(saved['rng'])
        epoch,position,order,best=saved['epoch'],saved['position'],saved['order'],saved['best'];previous_val=saved['previous_val']
    def losses(group):
        items=[features(row) for row in group]
        logits=models.detector_batch(model,[x[0] for x in items],[C.encode_text(row.sentence).to(args.device) for row in group])
        values=[]
        for row,prediction,(_,voice,target) in zip(group,logits,items):
            ctc=C.ctc_phoneme_loss(prediction,C.phonemes_to_ids(row.spoken,args.device))
            if system=='ctc-only':values.append(ctc)
            else:values.append(.8*ctc+.2*B.loss(tts_model,[(C.extract_phoneme_sequence(prediction),voice,target)]))
        return torch.stack(values).mean()
    while epoch<args.detector_epochs:
        if not order:order=list(range(len(rows['train'])));random.shuffle(order)
        groups=list(S.chunks(order,args.detector_batch));model.train()
        for index in range(position,len(groups)):
            started=time.perf_counter();optimizer.zero_grad(set_to_none=True);value=0.
            group=[rows['train'][i] for i in groups[index]]
            for micro in S.chunks(group,args.detector_microbatch):
                loss=losses(micro)
                if not torch.isfinite(loss):raise ValueError('Nonfinite detector loss')
                weight=len(micro)/len(group);(loss*weight).backward();value+=loss.item()*weight
            optimizer.step();synchronize(args.device);position=index+1
            S.log(args.folder,system+'-progress',epoch=epoch+1,batch=position,batches=len(groups),loss=value,seconds=time.perf_counter()-started)
            pause=budget(args) or (args.folder.parent/'STOP_AFTER_CHECKPOINT').exists()
            if pause:safe_pause(args,path,local,model,optimizer,epoch,position,order,best,previous_val=previous_val)
            if position==1 or position%args.checkpoint_every==0:
                checkpoint(path,local,model,optimizer,epoch,position,order,best,previous_val=previous_val)
        model.eval();validation=0.
        with torch.no_grad():
            for group in S.chunks(rows['validation'],args.detector_microbatch):validation+=losses(group).item()*len(group)
        validation/=len(rows['validation'])
        if validation<best:
            best=validation;S.save(folder/'best.pt',dict(config=local,model=model.state_dict(),epoch=epoch+1,validation_loss=validation))
        increased=previous_val is not None and validation>previous_val
        previous_val=validation;epoch+=1;position=0;order=[]
        S.log(args.folder,system,epoch=epoch,validation_loss=validation,stopped_on_increase=increased)
        done=increased or epoch>=args.detector_epochs
        checkpoint(path,local,model,optimizer,epoch,position,order,best,done,previous_val=previous_val,
                   stop_reason='validation_loss_increased' if increased else ('epoch_cap' if done else None))
        if done:break
    best_saved=S.load(folder/'best.pt',local,args.device);model.load_state_dict(best_saved['model'])
    result=E.evaluate(model,rows['test'],features,args.device,folder,args.smoke,args.condition)
    S.write(folder/'training-provenance.json',dict(config=local,completed_epochs=epoch,
        best_epoch=best_saved['epoch'],test_used_for_selection=False))
    print(system+' speaker macro: '+json.dumps(result['speaker_macro']),flush=True)
    del model,optimizer,tts_model
    if args.device.type=='cuda':torch.cuda.empty_cache()


def evaluate_checkpoint(args,rows,config,system):
    folder=args.folder/system
    best=folder/'best.pt';last=folder/'last.pt'
    if not best.exists() or not last.exists():
        raise ValueError('No validated checkpoint is available for '+system+'; finish at least one validation epoch')
    saved=torch.load(best,map_location='cpu',weights_only=True)
    if any(saved['config'].get(k)!=v for k,v in config.items()):raise ValueError('Evaluation configuration mismatch')
    progress=S.load(last,saved['config'])
    if not progress['complete'] and not args.allow_partial_mdd:
        raise ValueError('MDD is unfinished. Use --allow-partial-mdd only for an explicitly partial final evaluation')
    model=models.Detector(args.width,args.profile).to(args.device);model.load_state_dict(saved['model'])
    _,_,features=load_features(args,config)
    result=E.evaluate(model,rows['test'],features,args.device,folder,args.smoke,args.condition)
    result.update(mdd_training_complete=progress['complete'],completed_epochs=progress['epoch'],
                  best_validation_epoch=saved['epoch'],
                  evaluation_note='Final comparison only; never use held-out metrics to select training settings',
                  full_tts_schedule=saved['config'].get('full_tts_schedule'),
                  completed_tts_updates=saved['config'].get('completed_tts_updates'))
    S.write(folder/'test_metrics.json',result)
