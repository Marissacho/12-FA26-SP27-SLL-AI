"""evaluate_models.py - Step 4 of fine-tuning: score models against our reference RTTMs.

Compares one or more prediction folders from finetuning/run_inference.py (for example the
VTC 2.0 baseline and our fine-tuned model) on the same split of our dataset.

    python finetuning/evaluate_models.py \
        --dataset /mnt/na1/eecs/srdesign/csar/data/finetune/sll_v1 \
        --model baseline=/mnt/na1/eecs/srdesign/csar/data/predictions/sll_v1/vtc20_baseline \
        --model run1=/mnt/na1/eecs/srdesign/csar/data/predictions/sll_v1/run1 \
        --output /mnt/na1/eecs/srdesign/csar/data/metrics/sll_v1

Writes to --output:
  <model>/<corpus>/<uri>.json   the client's metrics, in the format his notebook reads
                                ("vizualize VTC Metrics.ipynb": set METRICS_PATH = <output>/<model>)
  <model>.csv                   one row per recording (DER breakdown, per-class P/R/F1)
  comparison.csv                all models side by side, pooled over every test recording
and prints the comparison table.

Metrics:
  - The client's set from inference_and_metrics.py (pyannote.metrics): DER, diarization
    coverage/purity, segmentation coverage/purity, detection precision/recall/F, and
    identification precision/recall.
  - Per-class precision, recall and F1 for KCHI, OCH, MAL, FEM, and their average (AvgF1),
    as reported in the VTC papers and by the CS26-05 SpeechLab evaluate.py.

Needs pyannote.metrics:  pip install pyannote.metrics
"""

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.detection import DetectionPrecisionRecallFMeasure
from pyannote.metrics.diarization import DiarizationCoverage, DiarizationErrorRate, DiarizationPurity
from pyannote.metrics.identification import (
    IdentificationErrorRate,
    IdentificationPrecision,
    IdentificationRecall,
)
from pyannote.metrics.segmentation import (
    SegmentationCoverage,
    SegmentationPurity,
    SegmentationPurityCoverageFMeasure,
)

CLASSES = ("KCHI", "OCH", "MAL", "FEM")

# Same metrics, in the same order, as the client's inference_and_metrics.py.
CLIENT_METRICS = (DiarizationErrorRate, DiarizationCoverage, DiarizationPurity, SegmentationCoverage,
                  SegmentationPurity, DetectionPrecisionRecallFMeasure, SegmentationPurityCoverageFMeasure,
                  IdentificationPrecision, IdentificationRecall)


def load_rttm(path: Path, uri: str) -> Annotation:
    """Read one RTTM file into a pyannote Annotation (overlapping speech is kept)."""
    annotation = Annotation(uri=uri)
    if not path.exists():
        return annotation
    for i, line in enumerate(path.read_text().splitlines()):
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER" and float(fields[4]) > 0:
            start, duration = float(fields[3]), float(fields[4])
            annotation[Segment(start, start + duration), str(i)] = fields[7]
    return annotation


def merged(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def overlap_duration(a, b) -> float:
    """Time covered by both lists of merged intervals."""
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def class_durations(reference: Annotation, hypothesis: Annotation) -> dict:
    """Seconds of reference speech, predicted speech and correctly predicted speech per class."""
    out = {}
    for label in CLASSES:
        ref = merged((s.start, s.end) for s in reference.label_timeline(label))
        hyp = merged((s.start, s.end) for s in hypothesis.label_timeline(label))
        out[label] = {"ref": sum(e - s for s, e in ref), "hyp": sum(e - s for s, e in hyp),
                      "both": overlap_duration(ref, hyp)}
    return out


def prf(durations: dict) -> dict:
    """Precision, recall and F1 per class from summed durations; NaN when undefined."""
    scores = {}
    f1s = []
    for label in CLASSES:
        d = durations[label]
        p = d["both"] / d["hyp"] if d["hyp"] > 0 else math.nan
        r = d["both"] / d["ref"] if d["ref"] > 0 else math.nan
        if d["ref"] == 0 and d["hyp"] == 0:
            f1 = math.nan  # class absent from both: says nothing about the model
        elif d["ref"] == 0 or d["hyp"] == 0 or d["both"] == 0:
            f1 = 0.0
        else:
            f1 = 2 * p * r / (p + r)
        scores.update({f"P_{label}": p, f"R_{label}": r, f"F1_{label}": f1})
        if not math.isnan(f1):
            f1s.append(f1)
    scores["AvgF1"] = sum(f1s) / len(f1s) if f1s else math.nan
    return scores


def add_components(total: dict, components: dict) -> None:
    for key, value in components.items():
        total[key] = total.get(key, 0.0) + float(value)


def load_hearing_groups(csv_path: Path) -> dict:
    """Child id -> 'HI' or 'NH', from a SpeechLab-style speaker map CSV
    (columns child_ids and hearing_statuses, separated by '|')."""
    groups = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids = [x.strip() for x in (row.get("child_ids") or "").split("|") if x.strip()]
            statuses = [x.strip() for x in (row.get("hearing_statuses") or "").split("|") if x.strip()]
            if len(ids) == len(statuses):
                for child, status in zip(ids, statuses):
                    if status in ("HI", "NH"):
                        groups[child] = status
    return groups


def fmt(value) -> str:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score VTC predictions against our reference RTTMs.")
    parser.add_argument("--dataset", type=Path, required=True, help="folder from build_dataset.py")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"],
                        help="which recordings to score; 'all' = train + val + test (baseline only)")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=FOLDER",
                        help="name and run_inference.py output folder; repeat for each model")
    parser.add_argument("--output", type=Path, required=True, help="folder for metric files")
    parser.add_argument("--hearing-csv", type=Path,
                        help="optional SpeechLab-style CSV with child_ids/hearing_statuses for HI vs NH")
    args = parser.parse_args()

    split_names = ["train", "val", "test"] if args.split == "all" else [args.split]
    uris = list(dict.fromkeys(u.strip() for name in split_names
                              for u in (args.dataset / f"{name}.txt").read_text().splitlines() if u.strip()))
    if not uris:
        sys.exit(f"No recordings listed for split '{args.split}'.")
    corpus_of = {}
    with (args.dataset / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            corpus_of[row["uri"]] = row["corpus"]
    hearing = load_hearing_groups(args.hearing_csv) if args.hearing_csv else {}

    def groups_for(uri: str) -> list[str]:
        corpus = corpus_of.get(uri, "unknown")
        groups = ["all", f"corpus:{corpus}"]
        child = uri[len(corpus) + 1:][:4]  # VanDam names start with the child id, e.g. AR31_021108a
        if child in hearing:
            groups.append(f"hearing:{hearing[child]}")
        return groups

    models = []
    for spec in args.model:
        name, _, folder = spec.partition("=")
        rttm_dir = Path(folder) / "rttm"
        if not name or not rttm_dir.is_dir():
            sys.exit(f"--model must be NAME=FOLDER with predictions in FOLDER/rttm, got '{spec}'")
        models.append((name, rttm_dir))

    references = {u: load_rttm(args.dataset / "rttm" / f"{u}.rttm", u) for u in uris}
    args.output.mkdir(parents=True, exist_ok=True)
    comparison_rows = []

    for name, rttm_dir in models:
        missing = [u for u in uris if not (rttm_dir / f"{u}.rttm").exists()]
        if missing:
            print(f"WARNING [{name}]: {len(missing)} recordings have no prediction file; "
                  f"they count as all speech missed. e.g. {missing[:3]}")

        pooled = collections.defaultdict(lambda: {"der": {}, "ier": {},
                                                  "classes": {c: {"ref": 0.0, "hyp": 0.0, "both": 0.0}
                                                              for c in CLASSES},
                                                  "files": 0, "der_sum": 0.0})
        rows = []
        for uri in uris:
            reference = references[uri]
            hypothesis = load_rttm(rttm_dir / f"{uri}.rttm", uri)

            # The client's metrics, saved in his JSON format.
            client = {}
            for metric_class in CLIENT_METRICS:
                metric = metric_class()
                components = metric.compute_components(reference, hypothesis)
                client[metric_class.__name__] = {
                    "components": {k: float(v) for k, v in components.items()},
                    "value": float(metric.compute_metric(components)),
                }
            out_json = args.output / name / corpus_of.get(uri, "unknown") / f"{uri}.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps({uri: client}))

            der_c = client["DiarizationErrorRate"]["components"]
            ier_metric = IdentificationErrorRate()
            ier_c = {k: float(v) for k, v in ier_metric.compute_components(reference, hypothesis).items()}
            durations = class_durations(reference, hypothesis)
            total = der_c.get("total", 0.0) or math.nan
            row = {"uri": uri, "corpus": corpus_of.get(uri, "unknown"),
                   "ref_speech_s": der_c.get("total", 0.0),
                   "DER": client["DiarizationErrorRate"]["value"],
                   "DER_miss": der_c.get("missed detection", 0.0) / total,
                   "DER_FA": der_c.get("false alarm", 0.0) / total,
                   "DER_confusion": der_c.get("confusion", 0.0) / total,
                   "IER": float(ier_metric.compute_metric(ier_c)),
                   **prf(durations)}
            rows.append(row)

            for group in groups_for(uri):
                g = pooled[group]
                add_components(g["der"], der_c)
                add_components(g["ier"], ier_c)
                for c in CLASSES:
                    for k in ("ref", "hyp", "both"):
                        g["classes"][c][k] += durations[c][k]
                g["files"] += 1
                g["der_sum"] += row["DER"]

        with (args.output / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: (fmt(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

        for group, g in sorted(pooled.items()):
            total = g["der"].get("total", 0.0) or math.nan
            comparison_rows.append({
                "model": name, "group": group, "files": g["files"],
                "ref_speech_h": g["der"].get("total", 0.0) / 3600,
                "DER": DiarizationErrorRate().compute_metric(g["der"]) if g["der"].get("total") else math.nan,
                "DER_miss": g["der"].get("missed detection", 0.0) / total,
                "DER_FA": g["der"].get("false alarm", 0.0) / total,
                "DER_confusion": g["der"].get("confusion", 0.0) / total,
                "IER": IdentificationErrorRate().compute_metric(g["ier"]) if g["ier"].get("total") else math.nan,
                "mean_file_DER": g["der_sum"] / g["files"],
                **prf(g["classes"]),
            })

    with (args.output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows({k: (fmt(v) if isinstance(v, float) else v) for k, v in r.items()}
                         for r in comparison_rows)

    # Print the comparison: lower DER/IER is better, higher F1 is better.
    cols = ["DER", "DER_miss", "DER_FA", "DER_confusion", "IER", *[f"F1_{c}" for c in CLASSES], "AvgF1"]
    print(f"\nPooled over every {args.split} recording (DER/IER: lower is better; F1: higher is better)\n")
    print(f"{'group':22} {'model':14} {'files':>5} " + " ".join(f"{c:>9}" for c in cols))
    for group in sorted({r["group"] for r in comparison_rows}, key=lambda g: (g != "all", g)):
        for r in (r for r in comparison_rows if r["group"] == group):
            print(f"{group:22} {r['model']:14} {r['files']:>5} " + " ".join(f"{fmt(r[c]) or '-':>9}" for c in cols))
    print(f"\nPer-file results: {args.output}/<model>.csv   comparison: {args.output}/comparison.csv")
    print(f"Client notebook: set METRICS_PATH = \"{args.output}/<model>\"")


if __name__ == "__main__":
    main()
