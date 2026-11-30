# Fine-tuning VTC 2.0: first run (2026-11-30)

**Result:** after fine-tuning on our data, VTC 2.0's error on held-out test recordings dropped
from **58.9% to 41.7% DER**, and its average F1 over the four speaker classes rose from
**0.548 to 0.719**. The biggest gain was other-child speech (OCH), F1 0.27 → 0.65.

This page records exactly what was run, so the results can be shown without running anything
again. Commands are in [README.md](README.md).

## What was run

| Step | Script | What it did |
|---|---|---|
| 1. Build dataset | `build_dataset.py` | Paired each `.cha`-derived RTTM with its recording, cut audio to the transcribed part, converted to 16 kHz mono, split 50 / 10 / 40 by session |
| 2. Fine-tune | `finetune_vtc.py` | Continued training the VTC 2.0 checkpoint on the train split, choosing the checkpoint with the lowest validation loss |
| 3. Inference | `run_inference.py` | Ran the original VTC 2.0 (baseline) and the fine-tuned checkpoint on the same test split |
| 4. Evaluate | `evaluate_models.py` | Scored both against the reference RTTMs with pyannote.metrics |

## Data

- **Corpora:** Braunwald (CHILDES) and VanDam-5minute (HomeBank), from `configs/finetune/dataset.toml`.
- **Split:** 50% train, 10% validation, 40% test (client meeting, 10-26), with scikit-learn
  `GroupShuffleSplit`. Parts of the same session (e.g. `030528a`–`e`) always stay in one split.
- **Test set:** 136 recordings (78 Braunwald, 58 VanDam-5minute).
- **Hours per split and class:** see `summary.txt` in the dataset folder, saved in
  `results/sll_v1/summary.txt`.
- **Left out:** recordings with no matching audio, transcripts under 80% time-aligned, or under 80% of
  timed speech labeled KCHI/OCH/MAL/FEM. List with reasons in the dataset folder's `skipped.csv`.

## Settings

| Setting | Value |
|---|---|
| Starting model | VTC 2.0 (`coml/VTC-2` at commit `86757a9`, sha256 `8438b9a8…a177af7`) |
| Training code | `arxaqapi/vtc-finetune` (segma `3a1e789`) |
| Learning rate | 1e-5 (VTC 2.0 default) |
| Batch size | 32 (default 128; the GPU was shared with another job) |
| Precision | bf16-mixed |
| Max epochs / early stopping | 20 / stop after 10 epochs without lower validation loss |
| Best checkpoint | epoch 0, validation loss 0.901 |
| Inference | VTC v2.0.2 `scripts/infer.py`, batch size 32, no thresholds (same for both models) |
| Hardware | `gpu-2024-a100a`, NVIDIA H100 80 GB (shared) |

## Results

Pooled over all test audio. DER and IER: lower is better. F1: higher is better.

| Group | Model | Files | DER | Missed | False alarm | Confusion | IER | F1 KCHI | F1 OCH | F1 MAL | F1 FEM | Avg F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| All | VTC 2.0 baseline | 136 | 0.589 | 0.285 | 0.172 | 0.133 | 0.603 | 0.654 | 0.270 | 0.594 | 0.676 | 0.548 |
| All | **Fine-tuned (run1)** | 136 | **0.417** | **0.128** | 0.193 | **0.095** | **0.417** | **0.808** | **0.649** | **0.649** | **0.770** | **0.719** |
| Braunwald | VTC 2.0 baseline | 78 | 0.682 | 0.334 | 0.218 | 0.130 | 0.700 | 0.596 | 0.228 | 0.601 | 0.638 | 0.516 |
| Braunwald | **Fine-tuned (run1)** | 78 | **0.468** | **0.163** | 0.245 | **0.061** | **0.468** | **0.806** | **0.660** | **0.662** | **0.761** | **0.722** |
| VanDam-5minute | VTC 2.0 baseline | 58 | 0.339 | 0.151 | 0.048 | 0.140 | 0.342 | 0.793 | 0.530 | 0.574 | 0.764 | 0.665 |
| VanDam-5minute | **Fine-tuned (run1)** | 58 | **0.278** | **0.036** | 0.054 | 0.188 | **0.280** | **0.813** | **0.533** | **0.625** | **0.793** | **0.691** |

## What the results mean

- **Fine-tuning helped on both corpora.** Missed speech fell the most (28.5% → 12.8%), which was the
  main error source for VTC 2.0, as the CS26-05 team also found.
- **Other-child speech improved the most** (F1 0.27 → 0.65), mostly on Braunwald.
- **Trade-offs:** false alarms rose slightly everywhere (17.2% → 19.3% overall), and on VanDam-5minute
  confusion between classes rose (14.0% → 18.8%) even though DER fell overall.

## Limitations

- **One child in Braunwald.** Braunwald follows a single child, so train and test contain the same
  child (different sessions). Part of the Braunwald gain is learning that child and family, which
  may not carry over to new children. VanDam-5minute has many children, and each of its test
  children appears in one session, so its smaller gain (DER 33.9% → 27.8%) is likely the better
  estimate for new children (to confirm: check that no VanDam test child also appears in train,
  `results/sll_v1/child_overlap.txt`).
- **Best epoch was the first.** Validation loss was lowest after one epoch and did not improve in the
  next 10. The validation set is small (10%), so this needs a second run to confirm, e.g. a lower
  learning rate or validation more often within the first epoch.
- **One run, one seed (42).** Results have not been repeated yet.
- **Not comparable to SpeechLab's VTC 2.0 numbers.** We cut each recording to its transcribed part and
  drop unlabeled speakers; they scored whole files.

## Where everything is

On the server (`gpu-2024-a100a`):

```
~/                                   /home.na1/ad.wsu.edu/quan.ho/pvt
├── 12-FA26-SP27-SLL-AI/             team repo, branch finetuning-vtc
├── vtc-finetune/                    training environment + VTC 2.0 weights (VTC-2.0/model/)
├── vtc-2.0.2/                       VTC v2.0.2 inference code
└── ffmpeg8/                         FFmpeg 8.1 shared libraries (needed by torchcodec)

/mnt/na1/eecs/srdesign/csar/data/
├── raw/<Corpus>/                    downloaded recordings and transcripts
├── processed/<Corpus>/              speaker maps and RTTMs
├── finetune/sll_v1/                 step 1: wav/, rttm/, train/val/test.txt, manifest.csv, skipped.csv, summary.txt
├── runs/sll_v1_run1/                step 2: checkpoints/, logs/, config.yml
├── predictions/sll_v1/
│   ├── vtc20_baseline/              step 3: baseline rttm/, run_info.json
│   └── run1/                        step 3: fine-tuned rttm/, run_info.json
└── metrics/
    ├── sll_v1_baseline/             step 4: baseline alone
    └── sll_v1/                      step 4: comparison.csv, baseline.csv, run1.csv, <model>/<corpus>/*.json
```

Small copies of the reports (no audio or transcripts) are in `results/sll_v1/` next to this page.

## Next steps

1. Run a second training to check the epoch-0 result: `train.lr=1.0e-6`, new `--output` folder.
2. Add more corpora with matching audio to `dataset.toml` (only Braunwald and VanDam-5minute so far).
3. Hold out whole children for testing, so results reflect new children.
4. Plot per-file results with the client's notebook (`METRICS_PATH = .../metrics/sll_v1/<model>`).
