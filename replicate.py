"""Run the corrected reconstruction in explicit, resumable stages."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import traceback
import torch
import data as D
import evaluation as E
import state as S
import training as T

ROOT=Path(__file__).resolve().parent


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','weights','acoustic','cache','baseline','baselines','tts','sequential','evaluate','all','report','status'])
    p.add_argument('--data',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--root',type=Path,default=ROOT/'runs')
    p.add_argument('--weights',type=Path,default=ROOT/'weights')
    p.add_argument('--cache-root',type=Path,help='Optional relocatable feature-cache parent, e.g. fast Colab local storage')
    p.add_argument('--speaker',type=Path)
    p.add_argument('--conditions',nargs='+',choices=['unseen','seen'],default=['unseen','seen'])
    p.add_argument('--profile',choices=['table','prose'],default='table')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--acoustic-microbatch',type=int,default=16)
    p.add_argument('--detector-microbatch',type=int,default=4)
    p.add_argument('--tts-microbatch',type=int,default=32)
    p.add_argument('--tts-checkpoint-frames',type=int,default=64,help='Activation recomputation chunk length; zero disables it')
    p.add_argument('--checkpoint-every',type=int,default=10)
    p.add_argument('--max-updates',type=int,default=0,help='Pause safely after this many optimizer updates in this invocation; zero is unlimited')
    p.add_argument('--allow-partial-tts',action='store_true',help='Explicitly evaluate a shortened TTS experiment; this does not reproduce the full paper schedule')
    p.add_argument('--allow-partial-mdd',action='store_true',help='Allow final evaluation of a validated but unfinished MDD experiment')
    p.add_argument('--systems',nargs='+',choices=['ctc-only','multi-task'],default=['ctc-only','multi-task'])
    p.add_argument('--smoke',action='store_true',help='Tiny random-backbone execution check in a separate output directory; never paper results')
    return p


def bootstrap_speaker(args):
    if args.speaker.is_file():return
    previous=ROOT.parent/'mispronunciation-phase3/weights/ge2e.pt'
    args.speaker.parent.mkdir(parents=True,exist_ok=True)
    if previous.is_file():
        import shutil
        shutil.copy2(previous,args.speaker)
    else:
        import urllib.request
        url='https://raw.githubusercontent.com/resemble-ai/Resemblyzer/master/resemblyzer/pretrained.pt'
        temporary=args.speaker.with_suffix('.part')
        with urllib.request.urlopen(url,timeout=90) as response,temporary.open('wb') as output:
            import shutil
            shutil.copyfileobj(response,output)
        temporary.replace(args.speaker)


def main(argv=None):
    a=parser().parse_args(argv)
    if min(a.acoustic_microbatch,a.detector_microbatch,a.tts_microbatch,a.checkpoint_every)<1 or a.max_updates<0 or a.tts_checkpoint_frames<0:
        raise ValueError('Batch sizes and checkpoint interval must be positive; update budget cannot be negative')
    a.root=a.root.resolve();a.data=a.data.resolve();a.weights=a.weights.resolve()
    a.cache_root=a.cache_root.resolve() if a.cache_root is not None else None
    a.speaker=(a.speaker or a.weights/'ge2e.pt').resolve();a.device=torch.device(a.device)
    a.root.mkdir(parents=True,exist_ok=True)
    if a.command=='report':E.report(a.root);return
    if a.command=='status':
        for condition in a.conditions:
            folder=a.root/condition
            print(condition)
            for relative in ['acoustic_last.pt','tts_last.pt','ctc-only/last.pt','multi-task/last.pt']:
                path=folder/relative
                if path.exists():
                    saved=torch.load(path,map_location='cpu',weights_only=True)
                    print(relative,{k:saved.get(k) for k in ['epoch','position','next','complete']})
                else:print(relative,'not started')
        return
    if a.device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA is unavailable')
    if not a.smoke and a.device.type!='cuda' and a.command not in ['prepare','weights']:
        raise ValueError('Full training requires a GPU; no silent CPU fallback')
    if a.smoke:
        if a.root==ROOT/'runs':raise ValueError('Supply a separate --root for smoke checks')
        a.width=16;a.acoustic_epochs=1;a.acoustic_batch=2;a.acoustic_microbatch=2
        a.detector_epochs=1;a.detector_batch=2;a.detector_microbatch=2
        a.tts_steps=2;a.tts_batch=2;a.tts_microbatch=2
    else:
        a.width=512;a.acoustic_epochs=50;a.acoustic_batch=32
        a.detector_epochs=1000;a.detector_batch=96;a.tts_steps=300000;a.tts_batch=32
    if a.acoustic_batch%a.acoustic_microbatch or a.detector_batch%a.detector_microbatch or a.tts_batch%a.tts_microbatch:
        raise ValueError('Actual microbatches must divide their effective batch')
    torch.set_num_threads(min(4,torch.get_num_threads()));S.seed(7);a.completed_this_process=0
    handle=S.lock(a.root)
    if sys.platform=='win32':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if a.command=='weights':
            bootstrap_speaker(a);T.initialize_source(a);print('Verified initialization files are ready.');return
        if not a.smoke and a.command not in ['prepare']:bootstrap_speaker(a)
        for condition in a.conditions:
            folder=a.root/condition
            if a.command in ['prepare','all'] or not (folder/'split.json').exists():D.prepare(a.data,folder,condition,a.smoke)
        tasks=(['acoustic','cache','baseline','tts','sequential'] if a.command=='all' else
               ['acoustic','cache','baseline'] if a.command=='baselines' else [a.command])
        for task in tasks:
            if task=='prepare':continue
            for condition in a.conditions:
                a.condition=condition;a.folder=a.root/condition
                manifest,rows=D.read(a.folder,a.data)
                if manifest['smoke']!=a.smoke:raise ValueError('Smoke and full-data runs must remain separate')
                config=T.settings(a,manifest);target=a.folder/'experiment.json'
                if target.exists() and json.loads(target.read_text())['config']!=config:
                    raise ValueError('Experiment configuration changed; use the matching command or a new --root')
                S.write(target,dict(config=config,paper='10.1109/TASLP.2024.3434497',
                    reproduction_status='reconstruction with explicit unresolved choices',
                    reference_acoustic_recipe='Mu-Y/mpl-mdd hparams/train.yaml, blob 30834e89923aab81d74b1b9ad120887545a3b4dc'))
                S.log(a.folder,'stage-start',task=task,condition=condition,smoke=a.smoke)
                if task=='acoustic':T.acoustic(a,rows,config)
                elif task=='cache':T.cache(a,rows,config)
                elif task=='baseline':T.detector(a,rows,config,'ctc-only')
                elif task=='tts':T.tts(a,rows,config)
                elif task=='sequential':T.detector(a,rows,config,'multi-task')
                elif task=='evaluate':
                    for system in a.systems:T.evaluate_checkpoint(a,rows,config,system)
                if task in ['baseline','sequential']:E.report(a.root)
        if a.command!='prepare':E.report(a.root)
    except T.Paused as error:
        print(str(error),flush=True)
        S.write(a.root/'last-invocation.json',dict(status='paused',reason=str(error),completed_updates=a.completed_this_process))
    except KeyboardInterrupt:
        print('Interrupted. The last atomic checkpoint is safe; rerun the same command.',flush=True)
    finally:
        if sys.platform=='win32':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        handle.close()


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        print('STOPPED: no completed training or paper scores are implied. Resolve the reported error before resuming.',file=sys.stderr)
        sys.exit(1)
