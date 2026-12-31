"""Named metrics, paired subject tests and honest paper-comparison exports."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from scipy import stats
import torch
import core as C
import metrics as M
import state as S

PAPER={'seen':{'ctc-only':{'correctness':.876,'accuracy':.856,'F1':.498},
               'multi-task':{'correctness':.901,'accuracy':.879,'F1':.525}},
       'unseen':{'ctc-only':{'correctness':.859,'accuracy':None,'F1':.475},
                 'multi-task':{'correctness':.874,'accuracy':.854,'F1':.494}}}


@torch.no_grad()
def evaluate(model, rows, features, device, folder, smoke, condition):
    model.eval();by_speaker=defaultdict(Counter);predictions=[]
    for row in rows:
        audio,_,_=features(row)
        predicted=C.decode_phonemes(model(audio,C.encode_text(row.sentence).to(device)))
        by_speaker[row.speaker_id].update(M.counts(row.canonical,row.spoken,predicted))
        predictions.append(dict(speaker=row.speaker_id,prompt=row.prompt_id,text=row.sentence,
            canonical=row.canonical,annotated=row.spoken,predicted=predicted,
            canonical_aligned=row.canonical_aligned,annotated_aligned=row.spoken_aligned))
    result=M.summarize(by_speaker)
    result.update(predictions=predictions,smoke=smoke,condition=condition,
        decoder='greedy CTC collapse',silence_policy='retain',
        evaluator='canonical-anchor-v1; not asserted identical to the unpublished paper evaluator')
    S.write(Path(folder)/'test_metrics.json',result)
    return result


def comparisons(folder):
    folder=Path(folder);manifest=json.loads((folder/'split.json').read_text())
    results={}
    for system in ['ctc-only','multi-task']:
        path=folder/system/'test_metrics.json'
        if path.exists():results[system]=json.loads(path.read_text())
    rows=[]
    for system,result in results.items():
        provenance_path=folder/system/'training-provenance.json'
        provenance=json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
        training_config=provenance.get('config',{})
        tts_updates=result.get('completed_tts_updates',training_config.get('completed_tts_updates'))
        full_tts=result.get('full_tts_schedule',training_config.get('full_tts_schedule'))
        mdd_complete=result.get('mdd_training_complete',True if provenance else None)
        for metric,score in result['speaker_macro'].items():
            target=PAPER[manifest['condition']][system].get(metric)
            rows.append(dict(condition=manifest['condition'],system=system,metric=metric,
                measured=score['mean'],paper=target,smoke=manifest['smoke'],
                difference=None if target is None or score['mean'] is None else score['mean']-target,
                completed_tts_updates=tts_updates,full_tts_schedule=full_tts,mdd_training_complete=mdd_complete))
    with (folder/'comparison.csv').open('w',newline='',encoding='utf-8') as output:
        writer=csv.DictWriter(output,fieldnames=['condition','system','metric','measured','paper','smoke','difference',
            'completed_tts_updates','full_tts_schedule','mdd_training_complete'])
        writer.writeheader();writer.writerows(rows)
    significance={}
    if len(results)==2:
        for metric in ['correctness','accuracy','F1','FRR','FAR','DER']:
            baseline,proposed=results['ctc-only']['per_speaker'],results['multi-task']['per_speaker']
            speakers=sorted(set(baseline)&set(proposed))
            pairs=[(baseline[s][metric],proposed[s][metric]) for s in speakers
                   if baseline[s][metric] is not None and proposed[s][metric] is not None]
            if len(pairs)<2:significance[metric]=dict(n=len(pairs),p_two_sided=None);continue
            a,b=np.array(pairs).T;delta=b-a
            p=1.0 if np.all(delta==0) else float(stats.ttest_rel(b,a).pvalue)
            significance[metric]=dict(n=len(pairs),p_two_sided=p if np.isfinite(p) else None,
                mean_difference=float(delta.mean()),multiple_comparison_adjustment='none',
                inference_scope='this reconstruction, not reproduction of the paper significance claims')
    S.write(folder/'comparison.json',dict(smoke=manifest['smoke'],rows=rows,paired_subject_t_tests=significance))
    return results


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);lines=['# Measured experiment progress','',
        'Unfinished stages have no result. Smoke metrics are execution checks, not scientific findings.','']
    for condition in ['unseen','seen']:
        folder=root/condition
        if not (folder/'split.json').exists():continue
        results=comparisons(folder)
        lines.extend([f'## {condition}','',f'Completed evaluations: {", ".join(results) or "none"}.','',
                      '| System | Correctness | Accuracy | F1 |','|---|---:|---:|---:|'])
        for system,result in results.items():
            scores=result['speaker_macro']
            def value(metric):
                v=scores[metric]['mean'];return 'undefined' if v is None else f'{v:.4f}'
            lines.append(f'| {system} | {value("correctness")} | {value("accuracy")} | {value("F1")} |')
        lines.append('')
        history=folder/'history.jsonl'
        if history.exists():
            entries=[json.loads(x) for x in history.read_text().splitlines() if x.strip()]
            fig,axes=plt.subplots(1,2,figsize=(10,3.4))
            plotted=False
            for stage in ['acoustic','ctc-only','multi-task']:
                values=[x for x in entries if x['stage']==stage and 'validation_loss' in x]
                if values:
                    axes[0].plot([x['epoch'] for x in values],[x['validation_loss'] for x in values],label=stage);plotted=True
            tts=[x for x in entries if x['stage']=='tts' and 'loss' in x]
            if tts:axes[1].plot([x['step'] for x in tts],[x['loss'] for x in tts]);plotted=True
            axes[0].set(xlabel='Epoch',ylabel='Validation loss',title='Validation history')
            axes[1].set(xlabel='TTS update',ylabel='Training loss',title='TTS history')
            if axes[0].lines:axes[0].legend()
            if plotted:
                fig.tight_layout();fig.savefig(folder/'training-curves.png',dpi=160)
                lines.extend([f'![Training curves]({condition}/training-curves.png)',''])
            plt.close(fig)
    (root/'progress-report.md').write_text('\n'.join(lines),encoding='utf-8')
