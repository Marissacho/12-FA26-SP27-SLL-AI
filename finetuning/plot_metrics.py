"""plot_metrics.py - charts for every metric written by finetuning/evaluate_models.py.

    python finetuning/plot_metrics.py --metrics /mnt/na1/eecs/srdesign/csar/metrics/sll_v1_baseline_all

Reads <metrics>/comparison.csv, <metrics>/<model>.csv and <metrics>/<model>/<corpus>/<uri>.json
and writes PNG charts (for the report) to <metrics>/plots/ (or --output):

  01_error_breakdown.png         DER split into missed speech, false alarm and confusion, per corpus
  02_f1_per_class.png            F1 for KCHI, OCH, MAL, FEM and their average, per corpus
  03_precision_recall.png        precision and recall per class, all recordings pooled
  04_client_metrics.png          the client's 9 pyannote metrics, averaged over recordings, per corpus
  05_all_metrics_per_recording.png   every metric as a box plot over recordings, one panel each
  per_recording/<metric>.png     the same box plots, one large chart per metric

Works for one model (e.g. the baseline on every recording) or several (baseline vs fine-tuned):
each model gets its own color, in the same order every time. Needs matplotlib.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ("KCHI", "OCH", "MAL", "FEM")
CLASS_NAMES = {"KCHI": "Key child", "OCH": "Other child", "MAL": "Male adult", "FEM": "Female adult"}

# Validated categorical palette (fixed order, never cycled). Slots 1-3 pass colorblind checks
# as a set, so up to three models are compared; more would not be distinguishable.
MODEL_COLORS = ("#257de0", "#f47230", "#00b894")
BREAKDOWN_COLORS = {"Missed speech": "#257de0", "False alarm": "#f47230", "Confusion": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

# The client's metrics (pyannote.metrics), as stored in his JSON files. DER is plotted from the CSV.
CLIENT_METRICS = {
    "DiarizationCoverage": ("Diarization coverage", True),
    "DiarizationPurity": ("Diarization purity", True),
    "SegmentationCoverage": ("Segmentation coverage", True),
    "SegmentationPurity": ("Segmentation purity", True),
    "SegmentationPurityCoverageFMeasure": ("Segmentation F-measure", True),
    "DetectionPrecisionRecallFMeasure": ("Detection F-measure", True),
    "IdentificationPrecision": ("Identification precision", True),
    "IdentificationRecall": ("Identification recall", True),
}
# Per-recording columns from <model>.csv: (label, higher is better)
CSV_METRICS = {
    "DER": ("Diarization error rate (DER)", False),
    "DER_miss": ("Missed speech (share of DER)", False),
    "DER_FA": ("False alarm (share of DER)", False),
    "DER_confusion": ("Confusion (share of DER)", False),
    "IER": ("Identification error rate", False),
    **{f"F1_{c}": (f"F1, {CLASS_NAMES[c]} ({c})", True) for c in CLASSES},
    "AvgF1": ("Average F1 over classes", True),
}


def num(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def style(ax, ylabel: str = "", ylim=None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    if ylim:
        ax.set_ylim(*ylim)


def title(fig, text: str, note: str = "") -> None:
    """Title and a one-line note at the top, then lay the plot out underneath them."""
    h = fig.get_figheight()
    fig.suptitle(text, x=0.01, y=1 - 0.12 / h, ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT)
    if note:
        fig.text(0.01, 1 - 0.47 / h, note, ha="left", va="top", fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / h))


def group_label(group: str, files: str) -> str:
    name = "All recordings" if group == "all" else group.split(":", 1)[1]
    return f"{name}\n({files} files)"


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def legend(ax, handles_labels=None, **kw) -> None:
    h, lab = handles_labels or ax.get_legend_handles_labels()
    ax.legend(h, lab, frameon=False, fontsize=9, labelcolor=TEXT, **kw)


def plot_error_breakdown(comparison, models, groups, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(groups) * len(models)), 4.2))
    width = 0.8 / len(models)
    for gi, group in enumerate(groups):
        for mi, model in enumerate(models):
            row = comparison.get((model, group))
            if not row:
                continue
            x = gi + (mi - (len(models) - 1) / 2) * width
            bottom = 0.0
            for (label, color), key in zip(BREAKDOWN_COLORS.items(), ("DER_miss", "DER_FA", "DER_confusion")):
                v = num(row[key])
                if math.isnan(v):
                    continue
                ax.bar(x, v, width * 0.92, bottom=bottom, color=color, edgecolor="white", linewidth=2,
                       label=label if gi == 0 and mi == 0 else None)
                bottom += v
            ax.text(x, bottom + 0.01, f"{bottom:.1%}", ha="center", va="bottom", fontsize=9, color=TEXT)
            if len(models) > 1:
                ax.text(x, -0.02, model, ha="center", va="top", fontsize=8, color=TEXT_2,
                        transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(groups)), [group_label(g, comparison[(models[0], g)]["files"]) for g in groups])
    if len(models) > 1:
        ax.tick_params(axis="x", pad=16)
    style(ax, "Share of reference speech time")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    legend(ax, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.3)
    title(fig, "Diarization error rate, by error type",
          "DER = missed speech + false alarm + confusion, pooled over recordings. Lower is better.")
    save(fig, out)


def plot_f1(comparison, models, groups, out: Path) -> None:
    keys = [f"F1_{c}" for c in CLASSES] + ["AvgF1"]
    names = list(CLASSES) + ["Average"]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4), sharey=True, squeeze=False)
    width = 0.8 / len(models)
    for ax, group in zip(axes[0], groups):
        for mi, model in enumerate(models):
            row = comparison.get((model, group))
            if not row:
                continue
            xs = [i + (mi - (len(models) - 1) / 2) * width for i in range(len(keys))]
            vals = [num(row[k]) for k in keys]
            ax.bar(xs, [0 if math.isnan(v) else v for v in vals], width * 0.92, color=MODEL_COLORS[mi],
                   edgecolor="white", linewidth=2, label=model)
            if len(models) == 1:
                for x, v in zip(xs, vals):
                    ax.text(x, (0 if math.isnan(v) else v) + 0.015, "n/a" if math.isnan(v) else f"{v:.2f}",
                            ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(keys)), names)
        ax.set_title(group_label(group, comparison[(models[0], group)]["files"]).replace("\n", " "),
                     fontsize=10, color=TEXT, loc="left")
        style(ax, "F1" if ax is axes[0][0] else "", (0, 1.05))
    if len(models) > 1:
        legend(axes[0][-1], loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
    title(fig, "F1 per speaker type",
          "Pooled over recordings. Higher is better. KCHI key child, OCH other child, MAL male adult, "
          "FEM female adult.")
    save(fig, out)


def plot_precision_recall(comparison, models, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    width = 0.8 / len(models)
    for ax, (prefix, name) in zip(axes, (("P", "Precision"), ("R", "Recall"))):
        for mi, model in enumerate(models):
            row = comparison.get((model, "all"))
            xs = [i + (mi - (len(models) - 1) / 2) * width for i in range(len(CLASSES))]
            vals = [num(row[f"{prefix}_{c}"]) for c in CLASSES]
            ax.bar(xs, [0 if math.isnan(v) else v for v in vals], width * 0.92, color=MODEL_COLORS[mi],
                   edgecolor="white", linewidth=2, label=model)
            if len(models) == 1:
                for x, v in zip(xs, vals):
                    ax.text(x, (0 if math.isnan(v) else v) + 0.015, "n/a" if math.isnan(v) else f"{v:.2f}",
                            ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_title(name, fontsize=10, color=TEXT, loc="left")
        style(ax, "Score" if prefix == "P" else "", (0, 1.05))
    if len(models) > 1:
        legend(axes[1], loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
    title(fig, "Precision and recall per speaker type, all recordings",
          "Precision: share of predicted time that was right. Recall: share of true speech found.")
    save(fig, out)


def load_per_recording(metrics_dir: Path, models) -> dict:
    """{model: {metric_key: {corpus: [values]}}} from <model>.csv and the client JSON files."""
    data = {}
    for model in models:
        per = {k: {} for k in list(CSV_METRICS) + list(CLIENT_METRICS)}
        for row in read_csv(metrics_dir / f"{model}.csv"):
            for key in CSV_METRICS:
                per[key].setdefault(row["corpus"], []).append(num(row[key]))
        for path in sorted((metrics_dir / model).glob("*/*.json")):
            corpus = path.parent.name
            for scores in json.loads(path.read_text()).values():
                for key in CLIENT_METRICS:
                    if key in scores:
                        per[key].setdefault(corpus, []).append(num(scores[key]["value"]))
        data[model] = per
    return data


def boxplot(ax, data, models, key, corpora) -> None:
    width = 0.8 / len(models)
    for mi, model in enumerate(models):
        series = [[v for v in data[model][key].get(c, []) if not math.isnan(v)] for c in corpora]
        xs = [i + (mi - (len(models) - 1) / 2) * width for i in range(len(corpora))]
        keep = [(x, s) for x, s in zip(xs, series) if s]
        if not keep:
            continue
        bp = ax.boxplot([s for _, s in keep], positions=[x for x, _ in keep], widths=width * 0.75,
                        patch_artist=True, showfliers=True, medianprops={"color": TEXT, "linewidth": 1.5},
                        whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": MODEL_COLORS[mi],
                                    "markeredgecolor": "white", "alpha": 0.8})
        for box in bp["boxes"]:
            box.set(facecolor=MODEL_COLORS[mi], edgecolor=MODEL_COLORS[mi], alpha=0.55)
    ax.set_xticks(range(len(corpora)), corpora)


def plot_per_recording(data, models, corpora, out_dir: Path, grid_path: Path) -> None:
    metrics = {**CSV_METRICS, **CLIENT_METRICS}
    ncols = 4
    nrows = math.ceil(len(metrics) / ncols)
    grid, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.1 * nrows), squeeze=False)
    for ax in axes.flat[len(metrics):]:
        ax.axis("off")
    for ax, (key, (label, higher)) in zip(axes.flat, metrics.items()):
        boxplot(ax, data, models, key, corpora)
        ax.set_title(f"{label}\n({'higher' if higher else 'lower'} is better)", fontsize=9, color=TEXT, loc="left")
        style(ax)

        fig, one = plt.subplots(figsize=(max(7, 2.2 * len(corpora)), 4))
        boxplot(one, data, models, key, corpora)
        style(one, label)
        if len(models) > 1:
            legend(one, ([plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[i], alpha=0.55) for i in range(len(models))],
                         models), loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
        counts = ", ".join(f"{c}: {sum(not math.isnan(v) for v in data[models[0]][key].get(c, []))}"
                           for c in corpora)
        title(fig, f"{label}, per recording",
              f"{'Higher' if higher else 'Lower'} is better. Box: middle half of recordings; line: median. "
              f"Recordings: {counts}.")
        save(fig, out_dir / f"{key}.png")
    if len(models) > 1:
        grid.legend([plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[i], alpha=0.55) for i in range(len(models))],
                    models, loc="upper right", bbox_to_anchor=(1, 1 - 0.1 / grid.get_figheight()), frameon=False, fontsize=10)
    title(grid, "Every metric, per recording, by corpus",
          "Each box shows how the metric varies across recordings: the box holds the middle half, "
          "the line is the median, dots are outliers.")
    save(grid, grid_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot every metric from evaluate_models.py.")
    parser.add_argument("--metrics", type=Path, required=True, help="--output folder of evaluate_models.py")
    parser.add_argument("--output", type=Path, help="where to write the PNGs (default: <metrics>/plots)")
    args = parser.parse_args()

    comparison_csv = args.metrics / "comparison.csv"
    if not comparison_csv.exists():
        sys.exit(f"Not found: {comparison_csv}. Run evaluate_models.py first.")
    rows = read_csv(comparison_csv)
    models = list(dict.fromkeys(r["model"] for r in rows))
    if len(models) > len(MODEL_COLORS):
        sys.exit(f"{len(models)} models found; these charts compare at most {len(MODEL_COLORS)}.")
    comparison = {(r["model"], r["group"]): r for r in rows}
    # Charts by corpus (and hearing group if present); "all" first.
    groups = sorted({r["group"] for r in rows if r["model"] == models[0]
                     and (r["group"] == "all" or r["group"].startswith("corpus:"))},
                    key=lambda g: (g != "all", g))
    corpora = [g.split(":", 1)[1] for g in groups if g != "all"]
    out = args.output or args.metrics / "plots"

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlepad": 8})
    print(f"Models: {', '.join(models)}   groups: {', '.join(groups)}")
    plot_error_breakdown(comparison, models, groups, out / "01_error_breakdown.png")
    plot_f1(comparison, models, groups, out / "02_f1_per_class.png")
    plot_precision_recall(comparison, models, out / "03_precision_recall.png")

    data = load_per_recording(args.metrics, models)
    # 04: the client's 9 metrics (DER from the CSV + his 8 others), mean over recordings per corpus.
    client_keys = ["DER", *CLIENT_METRICS]
    client_names = {"DER": "DER", **{k: v[0] for k, v in CLIENT_METRICS.items()}}
    fig, axes = plt.subplots(1, len(corpora), figsize=(6.5 * len(corpora), 4.6), sharey=True, squeeze=False)
    height = 0.8 / len(models)
    for ax, corpus in zip(axes[0], corpora):
        for mi, model in enumerate(models):
            means = []
            for key in client_keys:
                vals = [v for v in data[model][key].get(corpus, []) if not math.isnan(v)]
                means.append(sum(vals) / len(vals) if vals else math.nan)
            ys = [i + (mi - (len(models) - 1) / 2) * height for i in range(len(client_keys))]
            ax.barh(ys, [0 if math.isnan(m) else m for m in means], height * 0.92, color=MODEL_COLORS[mi],
                    edgecolor="white", linewidth=2, label=model)
            if len(models) == 1:
                for y, m in zip(ys, means):
                    ax.text((0 if math.isnan(m) else m) + 0.01, y, "n/a" if math.isnan(m) else f"{m:.2f}",
                            va="center", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(client_keys)), [client_names[k] for k in client_keys])
        ax.invert_yaxis()
        ax.set_title(corpus, fontsize=10, color=TEXT, loc="left")
        style(ax)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.yaxis.grid(False)
    if len(models) > 1:
        legend(axes[0][-1], loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
    title(fig, "The client's nine metrics, mean over recordings",
          "DER: lower is better. All others: higher is better.")
    save(fig, out / "04_client_metrics.png")

    plot_per_recording(data, models, corpora, out / "per_recording", out / "05_all_metrics_per_recording.png")
    print(f"\nDone. Charts are in {out}")


if __name__ == "__main__":
    main()
