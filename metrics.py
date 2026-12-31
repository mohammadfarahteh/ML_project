"""Phone recognition and canonical/annotated/predicted MDD evaluation.

Canonical anchors are aligned separately to the human and model sequences.
Insertions at a shared anchor are aligned to one another. This tie-breaking
convention is explicit because the authors' original evaluator is unavailable.
Silences are retained by default, as in the source pipeline.
"""
from collections import Counter, defaultdict
import math


def align(reference, prediction):
    m, n = len(reference), len(prediction)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    d[0] = list(range(n + 1))
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = min(d[i-1][j-1] + (reference[i-1] != prediction[j-1]),
                          d[i-1][j] + 1, d[i][j-1] + 1)
    pairs = []
    i, j = m, n
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (reference[i-1] != prediction[j-1]):
            i, j = i-1, j-1
            pairs.append((reference[i], prediction[j]))
        elif i and d[i][j] == d[i-1][j] + 1:
            i -= 1
            pairs.append((reference[i], None))
        else:
            j -= 1
            pairs.append((None, prediction[j]))
    return pairs[::-1]


def anchored(canonical, sequence):
    tokens, insertions = [], defaultdict(list)
    anchor = 0
    for expected, actual in align(canonical, sequence):
        if expected is None:
            insertions[anchor].append(actual)
        else:
            tokens.append(actual)
            anchor += 1
    return tokens, insertions


def counts(canonical, annotated, predicted):
    out = Counter(N=len(annotated), utterances=1)
    for actual, hypothesis in align(annotated, predicted):
        if actual is None:
            out['I'] += 1
        elif hypothesis is None:
            out['D'] += 1
        elif actual != hypothesis:
            out['S'] += 1
    human, human_ins = anchored(canonical, annotated)
    model, model_ins = anchored(canonical, predicted)

    def classify(expected, actual, hypothesis):
        if actual == expected:
            out['TA' if hypothesis == expected else 'FR'] += 1
        elif hypothesis == expected:
            out['FA'] += 1
        else:
            out['TR'] += 1
            out['CD' if hypothesis == actual else 'DE'] += 1

    for i in range(len(canonical) + 1):
        for actual, hypothesis in align(human_ins[i], model_ins[i]):
            classify(None, actual, hypothesis)
        if i < len(canonical):
            classify(canonical[i], human[i], model[i])
    return out


def scores(c):
    def ratio(a, b):
        return a / b if b else None
    n, s, d, i = (c.get(k, 0) for k in ('N', 'S', 'D', 'I'))
    tr, fr, fa, ta, cd, de = (c.get(k, 0) for k in ('TR', 'FR', 'FA', 'TA', 'CD', 'DE'))
    precision = ratio(tr, tr + fr)
    recall = ratio(tr, tr + fa)
    # An absent predicted-positive class with real positives has F1 = 0.
    f1 = ratio(2 * tr, 2 * tr + fr + fa)
    return dict(counts={k: c.get(k, 0) for k in
                       ('utterances','N','S','D','I','TA','FR','FA','TR','CD','DE')},
                correctness=ratio(n-s-d, n), accuracy=ratio(n-s-d-i, n),
                PER=ratio(s+d+i, n), precision=precision, recall=recall, F1=f1,
                FRR=ratio(fr, ta+fr), FAR=ratio(fa, fa+tr), DER=ratio(de, cd+de))


def summarize(per_speaker):
    total = Counter()
    by_speaker = {}
    for speaker, count in sorted(per_speaker.items()):
        total.update(count)
        by_speaker[speaker] = scores(count)
    macro = {}
    for metric in ('correctness','accuracy','PER','precision','recall','F1','FRR','FAR','DER'):
        values = [v[metric] for v in by_speaker.values() if v[metric] is not None]
        mean = sum(values) / len(values) if values else None
        sd = (math.sqrt(sum((v-mean)**2 for v in values)/(len(values)-1))
              if len(values) > 1 else None)
        macro[metric] = dict(mean=mean, sample_std=sd, defined_speakers=len(values))
    return dict(micro=scores(total), per_speaker=by_speaker, speaker_macro=macro)
