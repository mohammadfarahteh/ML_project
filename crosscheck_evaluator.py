"""Cross-check a defined subset against the pinned MIT-licensed reference scorer.

This is not a claim that the unpublished reconstruction-paper evaluator matches.
Silence policy and insertion alignment remain explicit choices in metrics.py.
"""
import ast
from itertools import product
from pathlib import Path
import metrics as M
import state as S


def run():
    source=Path(__file__).parent/'references/mpd_eval_reference.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    definitions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='mpd_stats']
    if len(definitions)!=1:raise ValueError('Pinned reference scorer function was not found')
    namespace={'EDIT_SYMBOLS':{'eq':'=','ins':'I','del':'D','sub':'S'}}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(source),'exec'),namespace)
    def alignment(a,b):
        result=[];i=j=0
        for x,y in M.align(a,b):
            op='I' if x is None else 'D' if y is None else '=' if x==y else 'S'
            result.append((op,None if x is None else i,None if y is None else j))
            i+=x is not None;j+=y is not None
        return result
    canonical=['aa','b','k'];passed=0
    for human_choices in product(range(3),repeat=3):
        human=[p if choice==0 else 'err' for p,choice in zip(canonical,human_choices) if choice!=2]
        for prediction_choices in product(range(3),repeat=3):
            predicted=[p if choice==0 else 'err' for p,choice in zip(canonical,prediction_choices) if choice!=2]
            reference=namespace['mpd_stats'](alignment(canonical,human),alignment(canonical,predicted),canonical,human,predicted)
            actual=M.counts(canonical,human,predicted)
            ours=tuple(actual[k] for k in ['TA','FR','FA','TR','CD','DE'])
            if ours!=reference:raise AssertionError((human,predicted,ours,reference))
            passed+=1
    return dict(cases_passed=passed,reference_file_sha256=S.sha(source),
        scope='canonical-anchor equality, substitutions and deletions; shared DP alignment; no silence or insertion policy equivalence claimed',
        original_paper_evaluator_available=False)


if __name__=='__main__':
    result=run();S.write(Path(__file__).parent/'evaluator-crosscheck.json',result);print(result)
