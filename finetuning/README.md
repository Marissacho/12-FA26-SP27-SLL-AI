# Fine-tuning VTC 2.0

Goal from the 11-16 client meeting: use VTC 2.0 as the baseline, fine-tune it on our
prepared data, and compare both models on the same held-out test set.

| Step | Script | Status |
|---|---|---|
| 1. Split the data 80/10/10 by hours | `data_preparation/make_splits.py` | done (`csar/data/{train,val,test}.txt`) |
| 2. Prepare audio and RTTMs for VTC | one-time command below | done for **test**; train and val not yet |
| 3. Run the baseline (and later the fine-tuned model) on the test set | `finetuning/run_inference.py` | baseline done |
| 4. Score and compare the models | `finetuning/evaluate_models.py` | baseline done |
| 5. Charts | `finetuning/plot_metrics.py` | baseline done |
| 6. Fine-tune VTC 2.0 (Beta, Spring 2027) | `finetuning/finetune_vtc.py` | tested, not yet run on the shared split |

**Current result:** `shared_v1_baseline`, the original VTC 2.0 on the 154 test recordings
from seven corpora. Overall DER 78.8%, average F1 0.41 (see the Alpha Prototype report, X.4).
Earlier runs on the old 50/10/40 `sll_v1` split are retired and should not be reported.

## Files

```
12-FA26-SP27-SLL-AI/
├── data_preparation/make_splits.py  step 1 (Rylan)
└── finetuning/
    ├── README.md                    this file
    ├── run_inference.py             step 3
    ├── evaluate_models.py           step 4
    ├── plot_metrics.py              step 5 (Joey)
    ├── finetune_vtc.py              step 6
    └── build_dataset.py             old step 1 for the retired sll_v1 split; not used with the shared split
```

Outputs stay on the server, never in the repo. `CSAR=/mnt/na1/eecs/srdesign/csar`:

```
$CSAR/
├── data/train.txt val.txt test.txt              step 1 output: the shared split (do not regenerate)
├── finetune/shared_v1/                          step 2 output: wav/, rttm/, test.txt, manifest.csv
├── predictions/shared_v1/vtc20_baseline/        step 3 output: rttm/ (154 files), run_info.json
├── metrics/shared_v1_baseline/                  step 4 output: comparison.csv, baseline.csv, baseline/<corpus>/*.json
│   └── plots/                                   step 5 output
└── runs/                                        step 6 output, one folder per fine-tuning run
```

## One-time setup on the server

1. Update the repo and install the team environment's packages (includes pyannote.metrics,
   pandas and matplotlib):

   ```bash
   cd ~/12-FA26-SP27-SLL-AI && git checkout main && git pull
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. VTC and segma read audio through `torchcodec`, which needs FFmpeg 4–8 **shared libraries**,
   and step 2 needs an `ffmpeg` command. If `which ffmpeg` prints nothing, install a prebuilt
   one in your home folder (no admin rights needed):

   ```bash
   cd ~ && curl -L -o ffmpeg8.tar.xz https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-shared-8.1.tar.xz
   mkdir -p ~/ffmpeg8 && tar -xf ~/ffmpeg8.tar.xz -C ~/ffmpeg8 --strip-components=1 && rm ~/ffmpeg8.tar.xz
   echo 'export LD_LIBRARY_PATH="$HOME/ffmpeg8/lib:$LD_LIBRARY_PATH"' >> ~/.bashrc
   echo 'export PATH="$HOME/ffmpeg8/bin:$PATH"' >> ~/.bashrc
   source ~/.bashrc
   ```

3. Step 6 runs in the client's `vtc-finetune` environment, which pins the right `segma`
   version and holds the VTC 2.0 weights (about 1.1 GB). If `uv` is missing, install it for
   your user with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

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

4. Step 3 runs inference with VTC **v2.0.2**, the last version that loads VTC 2.0 checkpoints
   (current VTC is 2.2). Skip its copy of the weights and reuse the ones from vtc-finetune:

   ```bash
   cd ~
   GIT_LFS_SKIP_SMUDGE=1 git clone --branch v2.0.2 --recurse-submodules https://github.com/LAAC-LSCP/VTC.git vtc-2.0.2
   cd vtc-2.0.2 && uv sync
   ```

## Step 1: the shared split

Rylan's `make_splits.py` splits each corpus 80/10/10 **by hours of audio** with seed 42, and
keeps all parts of a recording session (e.g. `030528a` to `030528e`) in the same set, so the
test set never contains a session the model trained on. Hall, HSLLD and FauseyTrio are left out.
It writes `train.txt`, `val.txt` and `test.txt` (1203 / 146 / 154 recordings) to `$CSAR/data/`.

**It has already been run. Do not run it again**: a new split changes the test set, and the
baseline and fine-tuned results would no longer be comparable. It refuses to overwrite the
files unless you pass `--force`. Recording names look like `Braunwald_0diary_020129`
(`<Corpus>_<path under recordings/>`).

## Step 2: prepare the audio and RTTMs

VTC needs 16 kHz mono WAV, and the scores are only fair if every second of the audio was
transcribed. For each recording in `test.txt` this step:

1. finds its audio in `data/raw/<Corpus>/recordings/` and its RTTM in `data/processed/<Corpus>/rttm/`,
   matched the same way as `make_splits.py`;
2. keeps only KCHI, OCH, MAL and FEM segments;
3. cuts the audio to the labeled part (first to last segment), so untranscribed speech is not
   scored as a false alarm, and converts it to 16 kHz mono WAV;
4. shifts the RTTM to match the cut audio;
5. writes `wav/`, `rttm/`, `test.txt` and `manifest.csv` (uri, corpus) to the output folder.

It was run once, as a pasted command, and prepared 154 of 154 test recordings (Braunwald 19,
Brent 21, EllisWeismer 55, Gleason 7, OCSC 31, POLER 6, VanDam-5minute 15). Train and val
still need the same treatment before step 6.

<details>
<summary>The command that was run</summary>

```bash
CSAR=/mnt/na1/eecs/srdesign/csar
D=$CSAR/data; OUT=$CSAR/finetune/shared_v1; export D OUT
cd ~/12-FA26-SP27-SLL-AI && source .venv/bin/activate
python - <<'EOF'
# Prepare Rylan's test split for VTC: 16 kHz mono WAV cut to the labeled part, plus matching RTTMs.
import collections, csv, glob, os, re, subprocess
D = os.environ.get("D", "/mnt/na1/eecs/srdesign/csar/data")
OUT = os.environ.get("OUT", "/mnt/na1/eecs/srdesign/csar/finetune/shared_v1")
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
CLASSES = {"KCHI", "OCH", "MAL", "FEM"}
os.umask(0o007)
test = [u.strip() for u in open(f"{D}/test.txt") if u.strip()]
want = set(test)
os.makedirs(f"{OUT}/wav", exist_ok=True); os.makedirs(f"{OUT}/rttm", exist_ok=True)
done, problems = {}, []
for corpus in sorted(os.listdir(f"{D}/raw")):
    rec_dir = f"{D}/raw/{corpus}/recordings"
    if not os.path.isdir(rec_dir):
        continue
    index = collections.defaultdict(list)  # same RTTM matching as make_splits.py
    for p in glob.glob(f"{D}/processed/{corpus}/rttm/**/*.rttm", recursive=True):
        if os.path.getsize(p) > 0:
            index[os.path.splitext(os.path.basename(p))[0]].append(p)
    for wav in sorted(glob.glob(f"{rec_dir}/**/*.wav", recursive=True)):
        rel = os.path.splitext(os.path.relpath(wav, rec_dir))[0].replace(os.sep, "/")
        uri = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{corpus}_{rel}")  # same naming as make_splits.py
        if uri not in want:
            continue
        cands = index.get(os.path.splitext(os.path.basename(wav))[0], [])
        if len(cands) > 1:
            cands = [p for p in cands if os.path.basename(os.path.dirname(p)) == os.path.basename(os.path.dirname(wav))]
        if len(cands) != 1:
            problems.append(f"{uri}: no single matching RTTM"); continue
        segs = []
        for line in open(cands[0]):
            f = line.split()
            if len(f) >= 10 and f[0] == "SPEAKER" and f[-3] in CLASSES and float(f[-6]) > 0:
                segs.append((float(f[-7]), float(f[-7]) + float(f[-6]), f[-3]))
        if not segs:
            problems.append(f"{uri}: no KCHI/OCH/MAL/FEM speech"); continue
        start, end = min(s for s, _, _ in segs), max(e for _, e, _ in segs)
        r = subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", wav,
                            "-t", f"{end - start:.3f}", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                            f"{OUT}/wav/{uri}.wav"], capture_output=True, text=True)
        if r.returncode != 0:
            problems.append(f"{uri}: ffmpeg failed: {r.stderr.strip()[-200:]}"); continue
        with open(f"{OUT}/rttm/{uri}.rttm", "w") as out:
            for s, e, lab in sorted(segs):
                out.write(f"SPEAKER {uri} 1 {s - start:.3f} {e - s:.3f} <NA> <NA> {lab} <NA> <NA>\n")
        done[uri] = corpus
        if len(done) % 25 == 0:
            print(f"  prepared {len(done)}/{len(test)}", flush=True)
missing = [u for u in test if u not in done]
with open(f"{OUT}/test.txt", "w") as f:
    f.writelines(u + "\n" for u in test if u in done)
with open(f"{OUT}/manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["uri", "corpus"]); w.writerows(done.items())
print(f"\nPrepared {len(done)} of {len(test)} test recordings into {OUT}")
print("By corpus:", dict(collections.Counter(done.values())))
for p in problems: print("  problem:", p)
not_found = [u for u in missing if not any(p.startswith(u + ":") for p in problems)]
if not_found: print(f"  {len(not_found)} not found in raw/*/recordings, e.g. {not_found[:3]}")
EOF
```

</details>

## Step 3: run the model on the test set

Run each model into its own folder; the script refuses to overwrite one. This is the command
that produced the current baseline:

```bash
cd ~/12-FA26-SP27-SLL-AI && source .venv/bin/activate
CSAR=/mnt/na1/eecs/srdesign/csar

python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 --split test \
    --dataset    $CSAR/finetune/shared_v1 \
    --checkpoint ~/vtc-finetune/VTC-2.0/model/best.ckpt \
    --config     ~/vtc-finetune/VTC-2.0/model/config.yml \
    --output     $CSAR/predictions/shared_v1/vtc20_baseline
```

It took about 5 minutes for the 154 recordings on one GPU. After fine-tuning (step 6), run the
same command with the run's best checkpoint and its `config.yml`, into a new folder:

```bash
python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 --split test \
    --dataset    $CSAR/finetune/shared_v1 \
    --checkpoint $CSAR/runs/shared_v1_run1/checkpoints/<best>.ckpt \
    --config     $CSAR/runs/shared_v1_run1/config.yml \
    --output     $CSAR/predictions/shared_v1/run1
```

- Never tune anything on the test split.
- No thresholds are used by default. To try VTC's tuned thresholds, add
  `--thresholds ~/vtc-2.0.2/thresholds/f1.yml` to **both** runs so the comparison stays fair.
- Each output folder gets a `run_info.json` with the exact checkpoint, recording list and command used.
- `--split all` runs on train + val + test together. It needs all three prepared in the
  dataset folder, and is only meaningful for the baseline: a fine-tuned model has already
  seen the train and val recordings.
- The fine-tuned checkpoint is trained with vtc-finetune's segma (`3a1e789`) and loaded by
  VTC 2.0.2's segma (`ea8a54b`). The model layers are the same in both, and a checkpoint from
  the trial run loaded correctly.

## Step 4: score and compare

```bash
python finetuning/evaluate_models.py --split test \
    --dataset $CSAR/finetune/shared_v1 \
    --model baseline=$CSAR/predictions/shared_v1/vtc20_baseline \
    --output $CSAR/metrics/shared_v1_baseline
```

To compare the baseline with a fine-tuned run, pass both models and a new output folder:

```bash
python finetuning/evaluate_models.py --split test \
    --dataset $CSAR/finetune/shared_v1 \
    --model baseline=$CSAR/predictions/shared_v1/vtc20_baseline \
    --model run1=$CSAR/predictions/shared_v1/run1 \
    --output $CSAR/metrics/shared_v1_run1
```

It prints one table, pooled over all test audio, with DER (and its missed / false alarm /
confusion parts), identification error rate, and F1 for each class plus their average.
Lower DER is better; higher F1 is better. Rows are repeated per corpus (from `manifest.csv`),
and per hearing group if you add `--hearing-csv` with a SpeechLab-style speaker map
(`child_ids`, `hearing_statuses` columns).

Files written:

- `comparison.csv`: the printed table, for the report and slides; also the input to step 5.
- `<model>.csv`: one row per recording, same columns as SpeechLab's `results_vtc20.csv`.
- `<model>/<corpus>/<uri>.json`: the client's nine pyannote metrics in his format, for
  `notebooks/vizualize VTC Metrics.ipynb` from JoeDumoulin/VTC_metrics_vizualization
  (set `METRICS_PATH = "<output>/<model>"`; that notebook uses an undefined `objs` from cell 6
  on, so add `objs = metric_objs` after cell 5 when running it from scratch).

A recording with no prediction file counts as all speech missed, and is reported as a warning.

## Step 5: charts

```bash
python finetuning/plot_metrics.py shared_v1_baseline
```

The argument is a folder name under `$CSAR/metrics/` (or a full path; `--base` changes the
parent folder). It reads `comparison.csv` and writes PNGs to `<folder>/plots/`:

- `der_comparison.png`: overall DER split into missed speech, false alarm and confusion, per model.
- `der_by_corpora.png`: DER per corpus and model.
- `f1_by_corpora.png`: average F1 per corpus and model.
- `class_f1 score_scores.png`, `class_precision_scores.png`, `class_recall_scores.png`:
  F1, precision and recall for KCHI, OCH, MAL and FEM, per model.

With two models in `comparison.csv` (step 4's comparison), every chart shows them side by side.

## Step 6: fine-tune (Beta)

**Before the first run**, prepare the train and val recordings the same way as step 2, into
the same `$CSAR/finetune/shared_v1` folder, so it holds `train.txt` and `val.txt` next to
`test.txt`. Then check which GPU is free with `nvidia-smi` and run in the background:

```bash
cd ~/12-FA26-SP27-SLL-AI
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup uv run --project ~/vtc-finetune python finetuning/finetune_vtc.py \
    --dataset     $CSAR/finetune/shared_v1 \
    --output      $CSAR/runs/shared_v1_run1 \
    --config-file ~/vtc-finetune/VTC-2.0/model/config.yml \
    --checkpoint  ~/vtc-finetune/VTC-2.0/model/best.ckpt \
    --set train.max_epochs=20 train.batch_size=32 \
    > logs/finetune_shared_v1_run1.txt 2>&1 &

tail -f logs/finetune_shared_v1_run1.txt
```

- Use a new `--output` folder for every run; the script refuses to mix runs.
- `--set` changes any value in the VTC config without editing it, e.g. `train.lr=1e-5`.
- The VTC docs ask for a 48 GB GPU at the reference batch size of 128. Start at 32. If you get
  `CUDA out of memory`, lower it or add `--precision bf16-mixed`.
- `max_epochs=20` and early stopping after 10 epochs without improvement are starting points,
  not tuned values. Training stops early when validation loss stops improving.
- Results: `checkpoints/` keeps the 3 best and the last checkpoint (about 1 GB each),
  `logs/` has `metrics.csv` with the loss per epoch, and `config.yml` is the exact config used.
- Then run steps 3–5 with the new checkpoint to compare it with the baseline.

## Where this came from

- `vtc-finetune` (arxaqapi): data layout and training loop for step 6.
- CS26-05 SpeechLab: running VTC 2.0 with `--checkpoint`/`--config` (step 3), and per-class
  F1 / AvgF1 and HI vs NH grouping (step 4). Their VTC 2.0 results on VanDam-5minute are in
  `results_vtc20.csv` in that repo, for a sanity check of our baseline.
- JoeDumoulin/VTC_metrics_vizualization: the metric set and JSON format in step 4.
