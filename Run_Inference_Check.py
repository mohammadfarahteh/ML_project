"""Read-only checkpoint inference on one fixed held-out utterance per condition."""
import json, zipfile, tempfile, subprocess, sys, pathlib
root=pathlib.Path.home()/'Downloads'/'mispronunciation-replication'
out=pathlib.Path.home()/'Downloads'/'Phase3_Inference_Evidence';out.mkdir(exist_ok=True)
# Locate source archives in the project or Downloads (no changes to source files).
for c in ('seen','unseen'):
 run=root/'runs'/c
 row=json.loads((run/'split.json').read_text())['partitions']['test'][0]
 candidates=list(root.rglob(row['archive_path']))
 if not candidates:candidates=list((root.parent).rglob(row['archive_path']))
 if not candidates:sys.exit('Cannot locate '+row['archive_path']+'; locate the dataset archive and copy it into the project folder.')
 with tempfile.TemporaryDirectory() as tmp:
  wav=pathlib.Path(tmp)/'sample.wav'
  with zipfile.ZipFile(candidates[0]) as z:wav.write_bytes(z.read(row['wav_name']))
  for system in ('ctc-only','multi-task'):
   dest=out/f'{c}-{system}.json'
   cmd=[sys.executable,str(root/'infer.py'),'--run',str(run),'--wav',str(wav),'--text',row['sentence'],'--system',system,'--json-out',str(dest)]
   if system=='multi-task':cmd+=['--speaker',str(root/'weights'/'ge2e.pt'),'--mel-out',str(out/f'{c}-mel.npy'),'--max-frames','500']
   subprocess.run(cmd,cwd=root,check=True)
   result=json.loads(dest.read_text());result.update(speaker=row['speaker_id'],prompt=row['prompt_id'],annotated=row['spoken'],canonical=row['canonical']);dest.write_text(json.dumps(result,indent=2))
with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
 for p in out.iterdir():
  if p.is_file():z.write(p,p.name)
print('Created',out.with_suffix('.zip'))
