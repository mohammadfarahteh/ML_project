# Implementation choices and remaining limits

## Addressed in this revision

- Separate code/output directories preserve every original phase3 checkpoint.
- Reference [27]'s public supervised acoustic recipe was read directly. This
  reconstruction now uses its base initialization, frozen CNN extractor,
  384/384 LeakyReLU phone head, separate 1e-5/3e-4 optimizer groups, batch 16
  accumulated to 32, output normalization and 50-epoch schedule. Actual wave
  augmentations are extracted verbatim from the pinned SpeechBrain revision:
  speed perturbation, frequency masking and time-chunk masking. This is a port
  of the referenced recipe, not a claim to recover the authors' exact checkpoint.
- The 40-phone list was compared directly to the reference file and matched.
  Original aligned L2 annotation pairs are now preserved for inspection/export.
- `--profile table` explicitly follows Table III: three text/post convolutions
  and one bidirectional audio GRU. `--profile prose` selects five convolutions,
  two audio GRUs and the additional 1024-unit postnet PreNet described in the
  prose. The default is the appendix profile. Neither choice can be proved to
  be the authors' actual code while that code is unavailable.
- Both seen/unseen are prepared and supported by all stage launchers. No
  reference-[27] speaker list is substituted for this paper's six held-out speakers.
- Acoustic checkpoint selection uses validation PER over the public recipe's
  epoch schedule; the old two-epoch stopping rule is removed. MDD stops after
  validation loss increases, with a 1000-epoch guard recorded as a deviation if
  reached. It does not stop merely because validation loss ties.
- Baselines are trained/evaluated before the TTS schedule. Baseline/proposed
  detector initialization and input partitions match. Frozen TTS has no trainable
  parameter gradients, while reconstruction gradients reach the detector.
- Atomic checkpoints resume within an epoch; source/split/code identities are
  checked. Manifests use ZIP basenames and content identities, not Windows-only
  absolute paths. Physical cache roots can move without changing the experiment.
- Optimized padded batching is tested against individual evaluation, including
  unequal lengths. Decoder activation checkpointing recomputes only deterministic
  decoder operations; BatchNorm and stochastic PreNet remain outside those
  recomputed blocks. A loss/gradient equivalence test covers this optimization.
- A partial TTS experiment requires an explicit flag and freezes a separate
  immutable TTS checkpoint, with the actual update count retained in provenance.
- Report generation exports real metrics, learning curves, paper comparisons,
  speaker aggregates and paired subject tests. No absent scores are filled in.
- A 729-case evaluator cross-check verifies a defined subset of count behavior
  against the public reference scorer. Functional tests separately cover insertion
  and deletion cases; broad evaluator equivalence is not asserted.

## Still unresolved or not completed

1. The reconstruction paper's author repository contains only a README marked
   for a future update. Exact author source, checkpoint identifiers, sentence
   IDs, gradient bridge implementation, lambda and some frontend/loss choices
   remain unavailable. Identical scores cannot be guaranteed.
2. The paper itself conflicts across prose and tables (CNN/GRU counts and speaker
   output dimensions) and has an ambiguous acoustic pretraining description.
   The reference-[27] initializer is an evidenced choice, not a verified recovery
   of the reconstruction paper's exact initial weights.
3. The local L2 annotations yield one fewer training recording per condition than
   Table I. Entropy selection uses common annotated prompts; exact author split
   equivalence is not claimed. The source files are not silently supplemented.
4. The acoustic recipe is a standalone PyTorch/Transformers port. The original
   recipe uses a pinned SpeechBrain implementation. Library versions, padding,
   feature normalization across batches and checkpoint-selection tie behavior
   can differ. The data sorting uses same-format WAV sizes as a duration order.
5. MDD effective batch 96 is accumulated from actual microbatches of four; TTS
   defaults to an actual batch of 32, made feasible by activation recomputation.
   Actual batching is explicit in each saved configuration. BatchNorm statistics depend
   on actual batch size. Model widths are never silently reduced on an error.
6. Mean per-utterance mel/stop loss reduction, lambda=1, straight-through collapsed
   phone gradients and the all-blank silence fallback are explicit implementation
   choices. The paper does not fully specify these details.
7. The MDD evaluator uses a canonical-anchor alignment and retains silences. The
   public reference scorer has different silence handling and warns it differs
   from the scorer used in its own paper. Original evaluator parity is unresolved.
8. Full-data training, final test scores and the comparison remain to be generated.
   Passing tests and diagnostic random-weight GPU updates do not demonstrate
   convergence, accuracy, a specific finishing date or identical paper results.
9. MPL is a separate baseline. Its original recipe, training source and license
   are retained under references for provenance, but no completed MPL experiment
   or scores are claimed. Those scripts require their upstream environment/data
   preparation; merely retaining them is not an integrated MPL implementation.
10. A trained compatible WaveRNN export and the paper's waveform/t-SNE/listening
    experiments remain missing. The vocoder interface alone is not a trained
    vocoder. Human ratings cannot be generated by this training pipeline.

## Sources

- Paper: https://doi.org/10.1109/TASLP.2024.3434497
- Author repository: https://github.com/dasanurag/mpd-tts
- Referenced acoustic recipe: https://github.com/Mu-Y/mpl-mdd/blob/main/hparams/train.yaml
- Reference recipe's SpeechBrain submodule: revision a262a18
- License and source identifiers: THIRD_PARTY.md and references/source-provenance.json
