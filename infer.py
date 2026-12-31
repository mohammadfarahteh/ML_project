"""Inference from this version's actual trained checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import core as C
import models
import state as S


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--wav',type=Path,required=True)
    p.add_argument('--text',required=True)
    p.add_argument('--system',choices=['ctc-only','multi-task'],default='ctc-only')
    p.add_argument('--json-out',type=Path)
    p.add_argument('--mel-out',type=Path)
    p.add_argument('--speaker',type=Path)
    p.add_argument('--max-frames',type=int,default=2000)
    a=p.parse_args()
    if not a.text.strip():p.error('Provide the sentence read aloud')
    if a.max_frames<1:p.error('--max-frames must be positive')
    acoustic_saved=torch.load(a.run/'acoustic_best.pt',map_location='cpu',weights_only=True)
    acoustic=models.Acoustic(config=acoustic_saved['architecture']).eval();acoustic.load_state_dict(acoustic_saved['model'])
    state=torch.load(a.run/a.system/'best.pt',map_location='cpu',weights_only=True);config=state['config']
    if config['smoke']:raise ValueError('Smoke weights are random; refusing to present smoke inference as a trained model')
    model=models.Detector(config['width'],config['profile']).eval();model.load_state_dict(state['model'])
    waveform=C.decode_waveform(a.wav.read_bytes())
    logits=model(acoustic.features(waveform[None])[0],C.encode_text(a.text))
    result=dict(text=a.text,predicted_phones=C.decode_phonemes(logits),system=a.system,
                reconstruction_status='paper-based reconstruction; see IMPLEMENTATION_NOTES.md')
    if a.mel_out:
        if a.system!='multi-task' or not a.speaker:p.error('Mel reconstruction requires multi-task and --speaker')
        speaker=C.SpeakerEncoder().eval();weights=torch.load(a.speaker,map_location='cpu',weights_only=True)
        weights=weights.get('model_state',weights);speaker.load_state_dict({k:weights[k] for k in speaker.state_dict()})
        voice=speaker(C.compute_mel_spectrogram(waveform,40))
        saved=torch.load(a.run/'multi-task/tts_frozen.pt',map_location='cpu',weights_only=True)
        tts=C.Reconstructor(config['width']).eval();tts.load_state_dict(saved['model'])
        _,mel,_=tts(C.extract_phoneme_sequence(logits),voice,a.max_frames)
        a.mel_out.parent.mkdir(parents=True,exist_ok=True);np.save(a.mel_out,mel.numpy())
        result['mel_file']=str(a.mel_out)
    if a.json_out:S.write(a.json_out,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
