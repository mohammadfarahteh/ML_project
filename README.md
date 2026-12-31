# Mispronunciation detection: corrected, auditable reconstruction

Paper: Das and Gutierrez-Osuna, *Improving Mispronunciation Detection Using
Speech Reconstruction*, IEEE/ACM TASLP 32 (2024), DOI 10.1109/TASLP.2024.3434497.

This version fixes identified implementation and experiment-management gaps.
It is a reconstruction, not the authors' released code or a guarantee of their
results. Their public repository currently contains only a placeholder README.
See IMPLEMENTATION_NOTES.md for resolved choices and remaining limitations.

## Start on this PC

Open this folder in File Explorer and double-click **Start_Baselines.cmd** to
prepare both conditions, train the reference-based acoustic adapters, build
caches and finish/evaluate both independent CTC-only baselines.

Alternatively, **Start_Training.cmd** runs the same baseline-first plan, then
300,000 TTS updates and reconstruction-assisted MDD for each condition.
Keep that normal Windows terminal open. The launcher prevents automatic system
sleep while running; it restores the normal sleep behavior on exit. Manually
shutting down the PC still stops training.

The launchers select the verified existing Python 3.12 CUDA environment on this
PC, with a project-local `.venv` preferred if present. This environment is not
included in the code ZIP. On a different PC, create it explicitly:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not reinstall PyTorch unnecessarily on a machine with a working CUDA setup.
Verify `torch.cuda.is_available()` before a full run. For subsequent examples,
`python` means the selected environment's interpreter.

## Data and initialization

The default dataset directory is `%USERPROFILE%\Downloads`. It must contain the
original TIMIT `archive.zip` and all 24 original L2-ARCTIC speaker ZIPs. Archives
remain compressed. Nothing uploads these recordings to a third party.

Both full-data splits have already been prepared on the current PC:

| Condition | L2 training | TIMIT | Validation | Test |
|---|---:|---:|---:|---:|
| unseen | 2,339 | 6,300 | 60 | 60 |
| seen | 2,519 | 6,300 | 60 | 60 |

One missing training annotation relative to Table I is recorded, not fabricated.
Exact author sentence IDs are not available. The 40-phone speech/silence list
matches the checked public recipe; blank and err give 42 output classes.

The corrected acoustic recipe initializes **facebook/wav2vec2-base**, not the
old base-960h ASR checkpoint. The public model download is pinned to a resolved
Hub commit and its bytes are hashed. GE2E speaker weights are reused locally
when available, or downloaded from the explicit Resemblyzer source.

```powershell
python replicate.py weights
```

If the managed terminal cannot resolve Hugging Face, this command must be run in
a normal terminal with network access. The launcher does this initialization
when needed; it does not substitute the wrong old acoustic checkpoint.

## Explicit stages and resume

```powershell
python start_training.py baselines
python start_training.py tts
python start_training.py sequential
python replicate.py report
python replicate.py status
```

All default to both `unseen` and `seen`. To focus on one condition, append
`--conditions unseen`. To use another dataset location append `--data PATH`.

Rerun exactly the same command to resume. Checkpoints include optimizer state,
RNG state, current epoch, shuffled order and next completed batch. TTS also saves
its learning-rate scheduler. Configuration and implementation identity are
checked before resume. Old phase3 checkpoints are deliberately not imported.

To pause cleanly, create an empty `STOP_AFTER_CHECKPOINT` file in the run root
(default `runs`). The next completed optimizer update is saved and execution
stops. Remove that file before resuming. Ctrl+C also stops execution; the last
atomic checkpoint remains safe, though work since it can repeat.

To measure a bounded portion without changing the experiment's total schedule:

```powershell
python start_training.py acoustic --conditions unseen --max-updates 5
```

The budget pauses the invocation; it does not falsely mark the stage complete.
The default acoustic recipe uses 50 epochs, actual batch 16 with accumulation to
32, frozen convolutional extractor, two 384-unit LeakyReLU layers, backbone LR
1e-5 and head LR 3e-4. MDD effective batch is 96, accumulated from batches of
four. TTS uses an actual batch of 32 with 64-frame decoder activation
checkpointing. This full TTS batch passed a longest-recording GPU diagnostic.

## A partial experiment before the deadline

**Start_Week_Plan.cmd** provides a concrete shortened comparison: complete both
baselines, train TTS to an absolute target of 25,000 updates per condition, then
train/evaluate reconstruction-assisted MDD and generate the report. Restarting
does not add another 25,000 updates; it resumes toward the same target. This is
not the paper's full schedule and is not a promise of finishing within a week.
The target is an explicit compute-budget choice, not a convergence threshold.

```powershell
python week_plan.py --target-tts-updates 25000
```

The paper explicitly specifies 300,000 TTS updates. If the deadline arrives
before that finishes, preserve the checkpoint and label the shortened run:

```powershell
python start_training.py sequential --allow-partial-tts
```

This freezes a separate copy of the current TTS weights and records the exact
number of completed TTS updates in the MDD provenance. Continuing TTS later
cannot silently change that frozen model. A shortened run is not the same
training protocol as the paper. Its accuracy is not promised.

If MDD itself is still unfinished at submission, evaluate its existing best
validation checkpoint explicitly, without calling the training complete:

```powershell
python replicate.py evaluate --systems ctc-only multi-task --allow-partial-mdd
```

This requires at least one completed validation epoch. It records the completed
epochs and partial status. Use the held-out results for the final comparison,
not repeated test-driven tuning.

## Results

Each condition produces `ctc-only/test_metrics.json` and, when actually trained,
`multi-task/test_metrics.json`. The evaluator reports correctness, accuracy,
PER, precision, recall, F1, FRR, FAR, DER, raw counts and per-speaker results.
`comparison.csv`, `comparison.json`, `training-curves.png` and the root
`progress-report.md` are generated from actual saved results. Paired two-sided
subject t-tests are included when enough paired speaker results exist, with no
claim to reproduce the original significance findings.

Missing experiments have no invented scores. The published reference values
are labeled separately. Test data never select checkpoints or train weights.

## Validation

```powershell
python -m unittest test_replication test_fast_tts -v
python crosscheck_evaluator.py
python replicate.py all --smoke --conditions unseen --root smoke-check
```

Smoke uses real recordings but tiny random models and short schedules. Its
metrics are marked `smoke: true` and cannot be used as scientific results.
The evaluator cross-check covers 729 specified cases against a pinned public
reference function; it does not establish equivalent silence/insertion policies
or equivalence to the unavailable paper evaluator.

## Inference and Colab

After a real model is trained:

```powershell
python infer.py --run runs/unseen --system ctc-only --wav recording.wav --text "The car is blue."
```

For a reconstruction mel, use `--system multi-task --mel-out reconstruction.npy
--speaker weights/ge2e.pt`. Actual waveform synthesis still needs a compatible
trained WaveRNN export; no such weights or human listening results are bundled.

The accompanying Colab notebook uses the same source package and stage commands,
stores checkpoints in the user's mounted Drive, and uses local feature caches.
Free Colab hardware/access/session lengths are variable. Switching hardware is
not a promise of a shorter finish time. Preserve the exact code, dataset ZIPs,
weights and run directory when migrating; do not copy a Windows virtualenv.
