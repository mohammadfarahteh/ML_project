"""Separate deadline MT variant; original training.py and checkpoint identities unchanged."""
import sys, math, random, time, json
from pathlib import Path
import torch
import training as T
import replicate
import core as C
import fast_tts as B
import models
import state as S
import evaluation as E
from training import load_features, require_tts_schedule, synchronize, budget, safe_pause, checkpoint

def detector(args,rows,config,system):
    _,_,features=load_features(args,config);S.seed(7)
    folder=args.folder/system;folder.mkdir(exist_ok=True)
    tts_model=None;local=dict(config,system=system)
    local.update(mt_initialization='ctc-only/best.pt',mt_lr=1e-4,mt_patience=3,mt_epoch_cap=4)
    baseline=args.folder/'ctc-only'/'best.pt'
    local['mt_baseline_sha256']=S.sha(baseline)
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
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    path=folder/'last.pt';epoch=position=0;order=[];best=math.inf;previous_val=None;bad_epochs=0
    if not path.exists():
        initial=S.load(baseline,dict(config,system='ctc-only'))
        model.load_state_dict(initial['model']);del initial
        S.log(args.folder,'mt-warm-start',source=str(baseline),lr=1e-4)
    if path.exists():
        saved=torch.load(path,map_location=args.device,weights_only=True)
        legacy=dict(local,mt_epoch_cap=2)
        if saved['config'] not in (local,legacy):raise ValueError('Incompatible MT checkpoint')
        if saved['config']==legacy:
            old_best=S.load(folder/'best.pt',legacy)
            old_best['config']=local
            S.save(folder/'best.pt',old_best)
            saved['config']=local
            if saved['complete'] and saved['epoch']==2 and saved.get('stop_reason')=='epoch_cap':saved['complete']=False; saved['stop_reason']=None
            S.save(path,saved)
        if saved['complete']:
            best_saved=S.load(folder/'best.pt',local,args.device);model.load_state_dict(best_saved['model'])
            E.evaluate(model,rows['test'],features,args.device,folder,args.smoke,args.condition);return
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);S.restore(saved['rng'])
        epoch,position,order,best=saved['epoch'],saved['position'],saved['order'],saved['best'];previous_val=saved['previous_val'];bad_epochs=saved.get('bad_epochs',0)
    def losses(group):
        items=[features(row) for row in group]
        logits=models.detector_batch(model,[x[0] for x in items],[C.encode_text(row.sentence).to(args.device) for row in group])
        values=[]
        for row,prediction,(_,voice,target) in zip(group,logits,items):
            ctc=C.ctc_phoneme_loss(prediction,C.phonemes_to_ids(row.spoken,args.device))
            if system=='ctc-only':values.append(ctc)
            else:values.append(.8*ctc+.2*B.loss(tts_model,[(C.extract_phoneme_sequence(prediction),voice,target)]))
        return torch.stack(values).mean()
    while epoch<4:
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
            if pause:safe_pause(args,path,local,model,optimizer,epoch,position,order,best,previous_val=previous_val,bad_epochs=bad_epochs)
            if position==1 or position%args.checkpoint_every==0:
                checkpoint(path,local,model,optimizer,epoch,position,order,best,previous_val=previous_val,bad_epochs=bad_epochs)
        model.eval();validation=0.
        with torch.no_grad():
            for group in S.chunks(rows['validation'],args.detector_microbatch):validation+=losses(group).item()*len(group)
        validation/=len(rows['validation'])
        if validation<best:
            bad_epochs=0
            best=validation;S.save(folder/'best.pt',dict(config=local,model=model.state_dict(),epoch=epoch+1,validation_loss=validation))
        else:bad_epochs+=1
        increased=bad_epochs>=3
        previous_val=validation;epoch+=1;position=0;order=[]
        S.log(args.folder,system,epoch=epoch,validation_loss=validation,stopped_on_increase=increased)
        done=increased or epoch>=4
        checkpoint(path,local,model,optimizer,epoch,position,order,best,done,previous_val=previous_val,bad_epochs=bad_epochs,
                   stop_reason='validation_patience_exhausted' if increased else ('epoch_cap' if done else None))
        if done:break
    best_saved=S.load(folder/'best.pt',local,args.device);model.load_state_dict(best_saved['model'])
    result=E.evaluate(model,rows['test'],features,args.device,folder,args.smoke,args.condition)
    S.write(folder/'training-provenance.json',dict(config=local,completed_epochs=epoch,
        best_epoch=best_saved['epoch'],test_used_for_selection=False))
    print(system+' speaker macro: '+json.dumps(result['speaker_macro']),flush=True)
    del model,optimizer,tts_model
    if args.device.type=='cuda':torch.cuda.empty_cache()


if __name__ == '__main__':
    # Archive the previous failed run manually before first invocation.
    a=replicate.parser().parse_args(sys.argv[1:])
    if a.command != 'sequential' or len(a.conditions)!=1:
        raise SystemExit('Use sequential --conditions unseen (or seen) --allow-partial-tts')
    folder=a.root.resolve()/a.conditions[0]/'multi-task'
    if (folder/'last.pt').exists():
        old=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if old['config'].get('mt_initialization')!='ctc-only/best.pt':
            raise SystemExit('Archive the original multi-task folder first; no files changed.')
        del old
    T.detector=detector
    replicate.main(sys.argv[1:])
