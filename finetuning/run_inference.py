"""run_inference.py - Step 3 of fine-tuning: run a VTC model on one split of our dataset.

Runs scripts/infer.py from VTC v2.0.2 (the version that loads VTC 2.0 checkpoints, the same
way the CS26-05 SpeechLab team ran it) on the recordings listed in <dataset>/<split>.txt.
Run it twice: once with the original VTC 2.0 weights (baseline) and once with our
fine-tuned checkpoint, then compare them with finetuning/evaluate_models.py.

    # baseline
    python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 \
        --dataset /mnt/na1/eecs/srdesign/csar/data/finetune/sll_v1 \
        --checkpoint ~/vtc-finetune/VTC-2.0/model/best.ckpt \
        --config ~/vtc-finetune/VTC-2.0/model/config.yml \
        --output /mnt/na1/eecs/srdesign/csar/data/predictions/sll_v1/vtc20_baseline

    # fine-tuned: same command with the run's checkpoint and config.yml
    python finetuning/run_inference.py --vtc-root ~/vtc-2.0.2 \
        --dataset /mnt/na1/eecs/srdesign/csar/data/finetune/sll_v1 \
        --checkpoint /mnt/na1/eecs/srdesign/csar/data/runs/sll_v1_run1/checkpoints/<best>.ckpt \
        --config /mnt/na1/eecs/srdesign/csar/data/runs/sll_v1_run1/config.yml \
        --output /mnt/na1/eecs/srdesign/csar/data/predictions/sll_v1/run1

Use --split all to run on every recording in the dataset (train + val + test), e.g. to
report how the original VTC 2.0 does on all of our data. Only use that for the baseline:
a fine-tuned model has already seen the train and val recordings.

Predictions are written to <output>/rttm/<uri>.rttm. Only the Python standard library is
needed here; the model itself runs in the VTC v2.0.2 uv environment.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VTC 2.0 inference on one dataset split.")
    parser.add_argument("--vtc-root", type=Path, required=True,
                        help="checkout of github.com/LAAC-LSCP/VTC at tag v2.0.2, after `uv sync`")
    parser.add_argument("--dataset", type=Path, required=True, help="folder from build_dataset.py")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"],
                        help="which recordings to run on; 'all' = train + val + test")
    parser.add_argument("--checkpoint", type=Path, required=True, help=".ckpt file to evaluate")
    parser.add_argument("--config", type=Path, required=True, help="config the checkpoint was trained with")
    parser.add_argument("--output", type=Path, required=True, help="new folder for this model's predictions")
    parser.add_argument("--thresholds", type=Path,
                        help="optional per-class thresholds (e.g. <vtc-root>/thresholds/f1.yml); "
                             "use the same setting for every model you compare")
    parser.add_argument("--device", default="cuda", choices=["cuda", "gpu", "cpu"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    os.umask(0o007)  # predictions are derived from protected audio: owner + group only
    split_names = ["train", "val", "test"] if args.split == "all" else [args.split]
    split_files = [args.dataset / f"{name}.txt" for name in split_names]
    infer_script = args.vtc_root / "scripts" / "infer.py"
    for path in (infer_script, args.dataset / "wav", *split_files, args.checkpoint, args.config):
        if not path.exists():
            sys.exit(f"Not found: {path}")
    if args.checkpoint.stat().st_size < 1_000_000:
        sys.exit(f"{args.checkpoint} is tiny: it is a git-lfs pointer, not the model weights.")
    if args.thresholds and not args.thresholds.exists():
        sys.exit(f"Not found: {args.thresholds}")
    if shutil.which("uv") is None:
        sys.exit("uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh")

    uris = list(dict.fromkeys(u.strip() for f in split_files for u in f.read_text().splitlines() if u.strip()))
    if not uris:
        sys.exit(f"No recordings listed for split '{args.split}'.")
    missing = [u for u in uris if not (args.dataset / "wav" / f"{u}.wav").exists()]
    if missing:
        sys.exit(f"{len(missing)} recordings in split '{args.split}' have no wav file, e.g. {missing[:3]}")
    if (args.output / "rttm").exists() and any((args.output / "rttm").iterdir()):
        sys.exit(f"{args.output}/rttm already has predictions. Use a new --output folder.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.split == "all":
        # infer.py takes one list file, so write the combined list next to the predictions.
        uris_file = args.output / "all.txt"
        uris_file.write_text("\n".join(uris) + "\n")
    else:
        uris_file = split_files[0]

    cmd = ["uv", "run", "scripts/infer.py",
           "--wavs", str(args.dataset.resolve() / "wav"),
           "--uris", str(uris_file.resolve()),
           "--checkpoint", str(args.checkpoint.resolve()),
           "--config", str(args.config.resolve()),
           "--output", str(args.output.resolve()),
           "--device", args.device,
           "--batch_size", str(args.batch_size)]
    if args.thresholds:
        cmd += ["--thresholds", str(args.thresholds.resolve())]

    # Record exactly what produced these predictions, for the report.
    (args.output / "run_info.json").write_text(json.dumps({
        "started": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(args.dataset.resolve()), "split": args.split, "n_recordings": len(uris),
        "checkpoint": str(args.checkpoint.resolve()), "config": str(args.config.resolve()),
        "thresholds": str(args.thresholds.resolve()) if args.thresholds else None,
        "command": cmd,
    }, indent=2))

    print(f"Running VTC on {len(uris)} {args.split} recordings...", flush=True)
    result = subprocess.run(cmd, cwd=args.vtc_root)
    if result.returncode != 0:
        sys.exit(f"VTC inference failed (exit code {result.returncode}). See the messages above.")

    written = sorted((args.output / "rttm").glob("*.rttm"))
    print(f"Done: {len(written)} prediction files in {args.output / 'rttm'}")
    if len(written) != len(uris):
        print(f"WARNING: expected {len(uris)} files, got {len(written)}.")


if __name__ == "__main__":
    main()
