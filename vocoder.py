"""Explicit checkpoint interface for a trained, compatible WaveRNN.

No Griffin-Lim or unrelated vocoder is substituted if weights are absent.
A TorchScript export must expose generate(mel, batched, target, overlap), with
mel shaped [1,80,frames]. Its companion JSON records its actual frontend.
"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile

EXPECTED_FRONTEND = dict(sample_rate=16000, n_mels=80, n_fft=800, hop_length=200,
                         fmin=55, fmax=7600, preemphasis=0.97,
                         mel_normalization='db_ref20_min100_range4_slaney')


def synthesize(mel, checkpoint, metadata_path, output):
    metadata=json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    if metadata.get('architecture')!='WaveRNN':
        raise ValueError('A trained WaveRNN checkpoint is required')
    mismatch={key:(metadata.get(key),value) for key,value in EXPECTED_FRONTEND.items()
              if metadata.get(key)!=value}
    if mismatch:
        raise ValueError(f'WaveRNN frontend does not match reconstructed mels: {mismatch}')
    if mel.ndim!=2 or mel.shape[1]!=80 or not torch.isfinite(mel).all():
        raise ValueError('Expected finite [frames,80] reconstructed mel')
    net=torch.jit.load(str(checkpoint),map_location='cpu').eval()
    if not hasattr(net,'generate'):
        raise ValueError('Export must expose generate(mel, batched, target, overlap)')
    with torch.inference_mode():
        audio=net.generate(mel.T.unsqueeze(0).cpu(),True,8000,400)
    audio=torch.as_tensor(audio).flatten().cpu().numpy()
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('WaveRNN returned empty or non-finite audio')
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    wavfile.write(str(output),16000,audio.astype(np.float32))
    return len(audio)/16000
