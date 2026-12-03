# Fine-tuning VTC 2.0

Goal from the 11-16 client meeting: use VTC 2.0 as the baseline, fine-tune it on our
prepared data, and compare both models on the same held-out test set.

| Step | Script | Status |
|---|---|---|
| 1. Build the dataset (pair audio + RTTM, 16 kHz mono, 50/10/40 split) | `finetuning/build_dataset.py` | ready |
| 2. Fine-tune VTC 2.0 | `finetuning/finetune_vtc.py` | ready |
| 3. Run baseline and fine-tuned models on the test set | `finetuning/run_inference.py` | ready |
| 4. Score and compare them | `finetuning/evaluate_models.py` | ready |

Steps 1–4 were tested end to end on a small fake corpus with the server's folder layout
(not on real data or a GPU yet). Step 1's output loads in segma's real dataset loader, and
step 4's JSON files load in the client's `vizualize VTC Metrics.ipynb`.

## Files

```
12-FA26-SP27-SLL-AI/
├── configs/finetune/dataset.toml   which corpora to use, split fractions, filters
└── finetuning/
    ├── README.md                   this file
    ├── build_dataset.py            step 1
    ├── finetune_vtc.py             step 2
    ├── run_inference.py            step 3
    └── evaluate_models.py          step 4
```

Outputs stay on the server, never in the repo:

```
/mnt/na1/eecs/srdesign/csar/data/
├── finetune/sll_v1/              step 1 output (wav/, rttm/, train.txt, val.txt, test.txt, summary.txt)
├── runs/sll_v1_run1/             step 2 output (checkpoints/, logs/, config.yml)
├── predictions/sll_v1/<model>/   step 3 output (rttm/, run_info.json)
└── metrics/sll_v1/               step 4 output (comparison.csv, <model>.csv, <model>/<corpus>/*.json)
```

## One-time setup on the server

1. Update the repo (the corpus configs were renamed on Nov 2):

   ```bash
   cd ~/12-FA26-SP27-SLL-AI && git pull
   ```

2. Install the team environment's packages (scikit-learn, numpy, pyannote.metrics):

   ```bash
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   Step 1 also needs an `ffmpeg` command. If `which ffmpeg` prints nothing, install the
   shared FFmpeg build described under item 3; VTC needs it anyway.

3. Step 2 runs in the client's `vtc-finetune` environment, which pins the right `segma`
   version and holds the VTC 2.0 weights (about 1.1 GB):

   ```bash
   cd ~
   GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules https://github.com/arxaqapi/vtc-finetune.git
   cd vtc-finetune && uv sync
   ```

   The server has no `git-lfs`, so download the weights directly. Use the **pinned commit**
   in the link: the Hugging Face repo was renamed to `coml/VTC-2` and its `main` branch now
   holds VTC 2.2, whose checkpoint does not load in VTC 2.0.2 (`No module named 'tomlkit'`).

   ```bash
   curl -L -o ~/vtc-finetune/VTC-2.0/model/best.ckpt \
       https://huggingface.co/coml/VTC-2/resolve/86757a9fdafcfca4d32db73a8ef3772accb55424/model/best.ckpt
   sha256sum ~/vtc-finetune/VTC-2.0/model/best.ckpt
   # must print 8438b9a822a3d80fe8bd24385df4c1133ab74dd69cc1f7ad14d89e753a177af7
   ```

   If `uv` is missing, install it for your user with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

   VTC and segma read audio through `torchcodec`, which needs FFmpeg 4–8 **shared libraries**.
   If the server has no FFmpeg, install a prebuilt one in your home folder (no admin rights needed):

   ```bash
   cd ~ && curl -L -o ffmpeg8.tar.xz https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-shared-8.1.tar.xz
   mkdir -p ~/ffmpeg8 && tar -xf ~/ffmpeg8.tar.xz -C ~/ffmpeg8 --strip-components=1 && rm ~/ffmpeg8.tar.xz
   echo 'export LD_LIBRARY_PATH="$HOME/ffmpeg8/lib:$LD_LIBRARY_PATH"' >> ~/.bashrc
   echo 'export PATH="$HOME/ffmpeg8/bin:$PATH"' >> ~/.bashrc
   source ~/.bashrc
   ```

   This also gives step 1 an `ffmpeg` command, so `--ffmpeg` is not needed.

4. Step 3 runs inference with VTC **v2.0.2**, the last version that loads VTC 2.0 checkpoints
   (current VTC is 2.2). Skip its copy of the weights and reuse the ones from vtc-finetune:

   ```bash
   cd ~
   GIT_LFS_SKIP_SMUDGE=1 git clone --branch v2.0.2 --recurse-submodules https://github.com/LAAC-LSCP/VTC.git vtc-2.0.2
   cd vtc-2.0.2 && uv sync
   ```

5. Step 4 needs pyannote.metrics in the team environment:

   ```bash
   cd ~/12-FA26-SP27-SLL-AI && source .venv/bin/activate && pip install pyannote.metrics
   ```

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
- **only N% of timed speech has a KCHI/OCH/MAL/FEM label**: too much speech comes from speakers
  mapped to SIL or missing from the speaker map (unknown adults, visitors, TV). Same problem:
  that speech would be taught as silence. Fix the speaker map, or lower `min_labeled_share`.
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

## Step 3: run the baseline and the fine-tuned model on the test set

The baseline can run before any fine-tuning is done, so it is the first real result to get.
Run each model into its own folder (it refuses to overwrite one):

```bash
cd ~/12-FA26-SP27-SLL-AI
DATA=/mnt/na1/eecs/srdesign/csar/data

# Baseline: the original VTC 2.0 weights
python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 \
    --dataset    $DATA/finetune/sll_v1 \
    --checkpoint ~/vtc-finetune/VTC-2.0/model/best.ckpt \
    --config     ~/vtc-finetune/VTC-2.0/model/config.yml \
    --output     $DATA/predictions/sll_v1/vtc20_baseline

# Fine-tuned: the best checkpoint and config.yml from the run folder
python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 \
    --dataset    $DATA/finetune/sll_v1 \
    --checkpoint $DATA/runs/sll_v1_run1/checkpoints/<best>.ckpt \
    --config     $DATA/runs/sll_v1_run1/config.yml \
    --output     $DATA/predictions/sll_v1/run1
```

- `--split test` is the default; never tune anything on the test split.
- No thresholds are used by default. To try VTC's tuned thresholds, add
  `--thresholds ~/vtc-2.0.2/thresholds/f1.yml` to **both** runs so the comparison stays fair.
- Each output folder gets a `run_info.json` with the exact checkpoint and command used.
- The fine-tuned checkpoint is trained with vtc-finetune's segma (`3a1e789`) and loaded by
  VTC 2.0.2's segma (`ea8a54b`). The model layers are the same in both and the checkpoint
  only stores the config, so it should load. If it does not, tell the team before working around it.

### Baseline on every recording (`--split all`)

To report how the original VTC 2.0 does on all of our data (train + val + test), for example
for the prototype report, run the baseline with `--split all` and score it the same way.
Only do this for the baseline: the fine-tuned model has already trained on the train and val
recordings, so its scores on them would not mean anything.

```bash
CSAR=/mnt/na1/eecs/srdesign/csar
python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 --split all \
    --dataset    $CSAR/finetune/sll_v1 \
    --checkpoint ~/vtc-finetune/VTC-2.0/model/best.ckpt \
    --config     ~/vtc-finetune/VTC-2.0/model/config.yml \
    --output     $CSAR/predictions/sll_v1/vtc20_baseline_all

python finetuning/evaluate_models.py --split all \
    --dataset $CSAR/finetune/sll_v1 \
    --model baseline=$CSAR/predictions/sll_v1/vtc20_baseline_all \
    --output $CSAR/metrics/sll_v1_baseline_all
```

The combined recording list is saved as `all.txt` in the predictions folder.

## Step 4: compare the models

```bash
python finetuning/evaluate_models.py \
    --dataset $DATA/finetune/sll_v1 \
    --model baseline=$DATA/predictions/sll_v1/vtc20_baseline \
    --model run1=$DATA/predictions/sll_v1/run1 \
    --output $DATA/metrics/sll_v1
```

It prints one table, pooled over all test audio, with DER (and its missed / false alarm /
confusion parts), identification error rate, and F1 for each class plus their average.
Lower DER is better; higher F1 is better. Rows are repeated per corpus, and per hearing group
if you add `--hearing-csv` with a SpeechLab-style speaker map (`child_ids`, `hearing_statuses`
columns), like `data/cha_to_vtc2_speaker_map_adjusted.csv` in the CS26-05 SpeechLab repo.

Files written:

- `comparison.csv`: the printed table, for the report and slides.
- `<model>.csv`: one row per recording, same columns as SpeechLab's `results_vtc20.csv`.
- `<model>/<corpus>/<uri>.json`: the client's nine pyannote metrics in his format. To plot them,
  open `notebooks/vizualize VTC Metrics.ipynb` from JoeDumoulin/VTC_metrics_vizualization and set
  `METRICS_PATH = "<output>/<model>"`. That notebook uses an undefined `objs` from cell 6 on;
  add `objs = metric_objs` after cell 5 when running it from scratch.

A recording with no prediction file counts as all speech missed, and is reported as a warning.

## Step 5: charts for every metric

```bash
pip install matplotlib        # once, in the same .venv as evaluate_models.py
python finetuning/plot_metrics.py --metrics $CSAR/metrics/sll_v1_baseline_all
```

`--metrics` is the `--output` folder from step 4. PNGs go to `<metrics>/plots/`:

- `01_error_breakdown.png`: DER split into missed speech, false alarm and confusion, per corpus.
- `02_f1_per_class.png`: F1 for KCHI, OCH, MAL, FEM and their average, per corpus.
- `03_precision_recall.png`: precision and recall per class, all recordings pooled.
- `04_client_metrics.png`: the client's nine metrics, mean over recordings, per corpus.
- `05_all_metrics_per_recording.png`: every metric as a box plot over recordings, one panel each.
- `per_recording/<metric>.png`: the same box plots as separate large charts.

It works with one model (the baseline on every recording) or up to three side by side (for
example baseline vs fine-tuned on the test split, from `$CSAR/metrics/sll_v1`).

## Where this came from

- `vtc-finetune` (arxaqapi): data layout and training loop for step 2.
- CS26-05 SpeechLab: running VTC 2.0 with `--checkpoint`/`--config` (step 3), and per-class
  F1 / AvgF1 and HI vs NH grouping (step 4). Their VTC 2.0 results on VanDam-5minute are in
  `results_vtc20.csv` in that repo, for a sanity check of our baseline.
- JoeDumoulin/VTC_metrics_vizualization: the metric set and JSON format in step 4.
