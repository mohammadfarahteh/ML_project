"""Complete both baselines and an explicitly shortened comparison experiment.

This plan does NOT reproduce the paper's full 300,000-update TTS schedule.
The absolute target makes restarts idempotent instead of adding more steps.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import torch
import state as S

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'runs')
    p.add_argument('--conditions',nargs='+',choices=['unseen','seen'],default=['unseen','seen'])
    p.add_argument('--target-tts-updates',type=int,default=25000)
    args,extra=p.parse_known_args()
    if not 1<=args.target_tts_updates<=300000:p.error('The target must be between 1 and 300000')
    args.root=args.root.resolve();args.root.mkdir(parents=True,exist_ok=True)
    marker=args.root/'week-plan.json'
    if marker.exists():
        import json
        previous=json.loads(marker.read_text())
        if previous['target_tts_updates']!=args.target_tts_updates:
            raise ValueError('The partial-experiment target changed; preserve this run and choose a new --root')
    S.write(args.root/'week-plan.json',dict(target_tts_updates=args.target_tts_updates,
        paper_tts_updates=300000,shortened_experiment=args.target_tts_updates<300000,
        warning='A work plan, not a promise of finishing within seven days or reproducing paper scores'))
    def run(stage,conditions,more=()):
        subprocess.run([sys.executable,'-X','utf8','-u','-B',str(ROOT/'start_training.py'),stage,
                        '--root',str(args.root),'--conditions',*conditions,*extra,*more],check=True,cwd=ROOT)
    run('baselines',args.conditions)
    for condition in args.conditions:
        checkpoint=args.root/condition/'tts_last.pt';completed=0
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True);completed=saved['next'];del saved
        remaining=args.target_tts_updates-completed
        if remaining>0:run('tts',[condition],['--max-updates',str(remaining)])
    run('sequential',args.conditions,['--allow-partial-tts'])
    run('report',args.conditions)
    print('Comparison plan completed. Report the actual TTS update counts and all deviations.',flush=True)


if __name__=='__main__':main()
