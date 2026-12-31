# Third-party source notices

Files under references originating from Mu-Y/mpl-mdd are retained for method
provenance and evaluator cross-checking under its MIT license. Copyright (c)
2022 Mu-Y. See references/LICENSE-Mu-Y.txt. Their original source names and
GitHub blob identifiers are recorded in source-provenance.json.

reference_augmentation.py contains verbatim selected definitions from
SpeechBrain revision a262a18, distributed under Apache License 2.0. See
references/LICENSE-SpeechBrain.txt. Source modules and credited authors:

- speechbrain/lobes/augment.py: Peter Plantinga (2020), Jianyuan Zhong (2020).
- speechbrain/processing/speech_augmentation.py: Peter Plantinga (2020).
- speechbrain/processing/signal_processing.py: Peter Plantinga (2020),
  Francois Grondin (2020), William Aris (2020), Samuele Cornell (2020).

The selected definitions are TimeDomainSpecAugment, SpeedPerturb, Resample,
DropFreq, DropChunk, compute_amplitude, convolve1d and notch_filter. Their
definitions are retained; imports are consolidated to allow standalone use.
No SpeechBrain training or original-paper replication claim follows from this
extraction. The separate reference scorer function is executed only by the
explicit cross-check script, without importing its SpeechBrain dependencies.

Pretrained acoustic and speaker model weights are not bundled in the source
ZIP. Their providers' licensing and provenance remain applicable.
