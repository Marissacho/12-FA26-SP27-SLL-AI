# Fine-tuning VTC 2.0

Goal from the 11-16 client meeting: use VTC 2.0 as the baseline, fine-tune it on our
prepared data, and compare both models on the same held-out test set.

| Step | Script | Status |
|---|---|---|
| 1. Build the dataset (pair audio + RTTM, 16 kHz mono, 50/10/40 split) | `finetuning/build_dataset.py` | ready |
| 2. Fine-tune VTC 2.0 | `finetuning/finetune_vtc.py` | ready |
| 3. Run baseline and fine-tuned models on the test set | VTC `v2.0.2` `scripts/infer.py` | next |
| 4. Score both with the client's metrics | `inference_and_metrics.py` from JoeDumoulin/VTC_metrics_vizualization | next |

## Files

```
12-FA26-SP27-SLL-AI/
├── configs/finetune/dataset.toml   which corpora to use, split fractions, filters
└── finetuning/
    ├── README.md                   this file
    ├── build_dataset.py            step 1
    └── finetune_vtc.py             step 2
```

Outputs stay on the server, never in the repo:

```
/mnt/na1/eecs/srdesign/csar/data/
├── finetune/sll_v1/   step 1 output (wav/, rttm/, train.txt, val.txt, test.txt, summary.txt)
└── runs/sll_v1_run1/  step 2 output (checkpoints/, logs/, config.yml)
```

## One-time setup on the server

1. Update the repo (the corpus configs were renamed on Nov 2):

   ```bash
   cd ~/12-FA26-SP27-SLL-AI && git pull
   ```

2. Step 1 needs scikit-learn and ffmpeg:

   ```bash
   source .venv/bin/activate
   pip install scikit-learn numpy
   which ffmpeg || pip install imageio-ffmpeg
   ```

   If the server has no `ffmpeg`, add
   `--ffmpeg "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"`
   to the step 1 commands.

3. Step 2 runs in the client's `vtc-finetune` environment, which pins the right `segma`
   version and holds the VTC 2.0 weights (about 1.1 GB):

   ```bash
   cd ~
   git lfs install
   git clone --recurse-submodules https://github.com/arxaqapi/vtc-finetune.git
   cd vtc-finetune && uv sync
   ls -lh VTC-2.0/model/best.ckpt   # must be about 1.1G; if it is a few bytes, run: cd VTC-2.0 && git lfs pull
   ```

   If `uv` is missing, install it for your user with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

## Step 1: build the dataset

Run from the repo root. Start with a dry run: it writes only the reports and tells you how
many hours each corpus and split has, and why any recordings were left out.

```bash
python finetuning/build_dataset.py configs/finetune/dataset.toml --dry-run
cat /mnt/na1/eecs/srdesign/csar/data/finetune/sll_v1/summary.txt
```

Look at `skipped.csv` next to it. Common reasons:

- **no matching recording**: the transcript has no audio in `raw/<Corpus>/recordings/`.
- **only N% of utterances have time bullets**: the transcript is not fully time-aligned. Its untimed
  speech would be taught to the model as silence, so it is left out (threshold in `dataset.toml`).
- **another transcript has the same name**: e.g. Braunwald `020129.cha` and `0diary/020129.cha`.
  Only an exact folder match is used, so one recording is never paired with the wrong transcript.

When the numbers look right, run it for real:

```bash
python finetuning/build_dataset.py configs/finetune/dataset.toml
```

What it does to each recording:

1. Keeps only KCHI, OCH, MAL and FEM segments (SIL is dropped).
2. Cuts the audio to the transcribed part (first to last timed utterance) and shifts the RTTM to match.
3. Converts the audio to 16 kHz mono WAV, which VTC requires.
4. Names it `<Corpus>_<path>`, e.g. `Braunwald_0diary_020129`, so names never collide across corpora.
5. Splits 50/10/40 with scikit-learn `GroupShuffleSplit`, per corpus. Parts of one session
   (`030528a` to `030528e`) always go to the same split, so the test set never contains a session
   the model trained on.

Re-running is safe: audio already converted is reused (add `--overwrite` to redo it), and the
RTTMs, split lists and reports are rewritten every time.

## Step 2: fine-tune

Check which GPU is free first with `nvidia-smi`, then run in the background:

```bash
cd ~/12-FA26-SP27-SLL-AI
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup uv run --project ~/vtc-finetune python finetuning/finetune_vtc.py \
    --dataset     /mnt/na1/eecs/srdesign/csar/data/finetune/sll_v1 \
    --output      /mnt/na1/eecs/srdesign/csar/data/runs/sll_v1_run1 \
    --config-file ~/vtc-finetune/VTC-2.0/model/config.yml \
    --checkpoint  ~/vtc-finetune/VTC-2.0/model/best.ckpt \
    --set train.max_epochs=20 train.batch_size=32 \
    > logs/finetune_sll_v1_run1.txt 2>&1 &

tail -f logs/finetune_sll_v1_run1.txt
```

- Use a new `--output` folder for every run; the script refuses to mix runs.
- `--set` changes any value in the VTC config without editing it, e.g. `train.lr=1e-5`.
- The VTC docs ask for a 48 GB GPU at the reference batch size of 128. Start at 32. If you get
  `CUDA out of memory`, lower it or add `--precision bf16-mixed`. Check GPU size with Rylan.
- `max_epochs=20` and early stopping after 10 epochs without improvement are starting points,
  not tuned values. Training stops early when validation loss stops improving.
- Results: `checkpoints/` keeps the 3 best and the last checkpoint (about 1 GB each),
  `logs/` has `metrics.csv` with the loss per epoch, and `config.yml` is the exact config used.

## Next: steps 3 and 4

3. Run inference on the test set with both models, using VTC tag `v2.0.2` (the current VTC is 2.2,
   which cannot load 2.0 checkpoints):
   `scripts/infer.py --wavs <dataset>/wav --uris <dataset>/test.txt --checkpoint <ckpt> --config <config.yml> --output <predictions>`
4. Score both prediction folders against `<dataset>/rttm` with the client's
   `inference_and_metrics.py` (pyannote.metrics), limited to the uris in `test.txt`.
