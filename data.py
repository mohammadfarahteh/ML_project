"""Frozen sentence splits with content identities and relocatable archive names."""
from dataclasses import asdict
from pathlib import Path
import json
import core as C
import state as S


def prepare(root, destination, condition, smoke=False):
    root=Path(root);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    phone_source=Path(__file__).parent/'references/arpa_phonemes'
    reference=[line.split()[0] for line in phone_source.read_text().splitlines() if line.strip()]
    if C.PHONEME_SET[1:-1]!=reference:raise ValueError('Phone inventory differs from reference [27]')
    timit=C.load_timit_samples(root/'archive.zip')
    learners=C.load_arctic_samples(root)
    adaptation,valid,test=C.partition_arctic(learners,condition)
    if len(timit)!=6300 or len(valid)!=60 or len(test)!=60:
        raise ValueError('Dataset counts differ; resolve the input data before training')
    if {x.speaker_id for x in adaptation}&C.TEST_SPEAKERS:raise ValueError('Speaker leakage')
    if {x.prompt_id for x in adaptation}&{x.prompt_id for x in valid}:raise ValueError('Validation leakage')
    if condition=='unseen' and {x.prompt_id for x in adaptation}&{x.prompt_id for x in test}:raise ValueError('Test leakage')
    full_counts=dict(l2=len(adaptation),timit=len(timit),validation=len(valid),test=len(test))
    if smoke:adaptation,timit,valid,test=adaptation[:4],timit[:4],valid[:2],test[:2]
    rows=dict(adaptation=adaptation,train=adaptation+timit,validation=valid,test=test)
    archives=sorted({row.archive_path for group in rows.values() for row in group},key=lambda p:p.name)
    digest_cache=destination.parent/'source-digests.json'
    previous=json.loads(digest_cache.read_text()) if digest_cache.exists() else {}
    sources=[]
    for path in archives:
        stat=path.stat();cached=previous.get(path.name,{})
        if cached.get('bytes')!=stat.st_size or cached.get('mtime_ns')!=stat.st_mtime_ns:
            print('Hashing archive: '+path.name,flush=True)
            cached=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=S.sha(path));previous[path.name]=cached
        sources.append(dict(name=path.name,bytes=cached['bytes'],sha256=cached['sha256']))
    S.write(digest_cache,previous)
    def encode(row):
        value=asdict(row);value['archive_path']=row.archive_path.name;return value
    manifest=dict(format=2,condition=condition,smoke=smoke,phone_inventory=C.PHONEME_SET,
                  counts={k:len(v) for k,v in rows.items()},full_data_counts=full_counts,
                  sources=sources,partitions={k:[encode(x) for x in v] for k,v in rows.items()},
                  split_method='greedy forward canonical-phone entropy; 30 common annotated prompts; interleaved train/validation/test selection',
                  author_prompt_ids_available=False,
                  data_discrepancy='One training annotation fewer than Table I; no recording was fabricated.')
    manifest['fingerprint']=S.identity(manifest)
    target=destination/'split.json'
    if target.exists() and json.loads(target.read_text())['fingerprint']!=manifest['fingerprint']:
        raise ValueError('Existing split differs. Preserve it and choose a new output directory.')
    S.write(target,manifest)
    print('Prepared '+condition+': '+json.dumps(manifest['counts']),flush=True)
    return manifest


def read(folder, root):
    manifest=json.loads((Path(folder)/'split.json').read_text())
    expected=manifest.pop('fingerprint')
    if S.identity(manifest)!=expected:raise ValueError('Manifest content identity mismatch')
    manifest['fingerprint']=expected
    for item in manifest['sources']:
        path=Path(root)/item['name']
        if not path.is_file() or path.stat().st_size!=item['bytes']:raise ValueError('Missing/changed archive: '+str(path))
    rows={k:[C.Utterance(**dict(row,archive_path=Path(root)/row['archive_path'])) for row in group]
          for k,group in manifest['partitions'].items()}
    return manifest,rows


def key(row):return row.speaker_id+'-'+row.prompt_id
