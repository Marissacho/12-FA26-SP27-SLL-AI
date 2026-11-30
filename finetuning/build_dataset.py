"""build_dataset.py - Step 1 of fine-tuning: build the VTC training set.

Pairs each RTTM made by data_preparation/cha_to_rttm/map_cha_to_rttm.py with its
recording, and writes the folder layout that vtc-finetune (segma) reads:

    <output>/
    ├── wav/<uri>.wav     16 kHz mono, cut to the part of the recording that was transcribed
    ├── rttm/<uri>.rttm   the same speech segments, shifted to match the cut audio
    ├── train.txt  val.txt  test.txt    one uri per line (50 / 10 / 40 by default)
    ├── manifest.csv      one row per recording: source files, split, hours
    ├── skipped.csv       recordings that were left out, and why
    └── summary.txt       hours per split, corpus and speaker class

Usage, from the repository root on the server:
    python finetuning/build_dataset.py configs/finetune/dataset.toml --dry-run
    python finetuning/build_dataset.py configs/finetune/dataset.toml

--dry-run only matches files and reports hours; it does not write any audio.
"""

import argparse
import collections
import csv
import os
import re
import shutil
import subprocess
import sys
import tomllib
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

CLASSES = ("KCHI", "OCH", "MAL", "FEM")  # the four VTC 2.0 classes; SIL is never written
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma"}
SAMPLE_RATE = 16_000
BULLET = re.compile(r"\x15(\d+)_(\d+)\x15")  # CHAT time bullet: ^U<start ms>_<end ms>^U


@dataclass
class Segment:
    start: float
    duration: float
    label: str

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class Item:
    """One recording that will become one uri in the dataset."""

    corpus: str
    rel: str  # path inside the corpus without extension, e.g. "0diary/020129"
    uri: str
    group: str  # recordings in the same group always land in the same split
    audio: Path
    rttm: Path
    cha: Path
    coverage: float
    segments: list[Segment]
    labeled_share: float = 1.0  # share of timed speech that has one of the four labels
    crop_start: float = 0.0
    crop_end: float | None = None
    duration: float = 0.0  # seconds of audio written (or expected, in a dry run)
    split: str = ""
    speech: dict = field(default_factory=dict)  # seconds of speech per class


def load_rttm(path: Path) -> list[Segment]:
    segments = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            segments.append(Segment(float(fields[3]), float(fields[4]), fields[7]))
    return segments


def read_cha_timing(cha_path: Path) -> tuple[float, list[tuple[float, float]]]:
    """Return (share of utterances with a time bullet, timed intervals of every speaker)."""
    text = cha_path.read_text(encoding="utf-8", errors="replace")
    # Same continuation-line handling as map_cha_to_rttm.py
    text = text.replace("\r\n", "\n").replace("\n\t", " ")
    utterances = [line for line in text.split("\n") if line.startswith("*")]
    intervals = []
    for line in utterances:
        bullet = BULLET.search(line)
        if bullet and int(bullet[2]) > int(bullet[1]):
            intervals.append((int(bullet[1]) / 1000, int(bullet[2]) / 1000))
    coverage = len(intervals) / len(utterances) if utterances else 0.0
    return coverage, intervals


def union_duration(intervals) -> float:
    """Total time covered by a list of (start, end) intervals, counting overlaps once."""
    total, current_start, current_end = 0.0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def index_audio(recordings: Path):
    """Map each audio file by its relative path (no extension) and by its bare name."""
    by_rel, by_stem = {}, collections.defaultdict(list)
    for path in recordings.rglob("*"):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            rel = path.relative_to(recordings).with_suffix("").as_posix()
            by_rel[rel] = path
            by_stem[path.stem].append(path)
    return by_rel, by_stem


def find_audio(rel: str, by_rel, by_stem, name_is_unique: bool) -> tuple[Path | None, str]:
    """Match by relative path first. Fall back to the bare file name only when no other
    transcript in the corpus has that name (Braunwald has both 020129 and 0diary/020129)."""
    if rel in by_rel:
        return by_rel[rel], ""
    matches = by_stem.get(Path(rel).name, [])
    if not matches:
        return None, "no matching recording"
    if not name_is_unique:
        return None, "another transcript has the same name and no recording matches this folder"
    if len(matches) > 1:
        return None, f"{len(matches)} recordings share this name; cannot tell which one"
    return matches[0], ""


def make_uri(corpus: str, rel: str) -> str:
    # RTTM files are space separated, so uris must not contain spaces.
    return re.sub(r"[^A-Za-z0-9_-]+", "_", f"{corpus}_{rel}")


def session_group(corpus: str, rel: str) -> str:
    """030528a ... 030528e are parts of one session, so they share a group."""
    rel_path = Path(rel)
    session = re.sub(r"[a-z]$", "", rel_path.name)
    parent = rel_path.parent.as_posix()
    return f"{corpus}/{session}" if parent == "." else f"{corpus}/{parent}/{session}"


def collect_corpus(corpus_cfg_path: Path, filters: dict, skipped: list) -> list[Item]:
    with corpus_cfg_path.open("rb") as f:
        cfg = tomllib.load(f)
    corpus = cfg["name"]
    transcripts = Path(cfg["paths"]["transcripts"])
    rttm_dir = Path(cfg["paths"]["output"]) / "rttm"
    recordings = Path(cfg["paths"].get("recordings", transcripts.parent / "recordings"))

    for folder, what in ((rttm_dir, "RTTM"), (recordings, "recordings"), (transcripts, "transcripts")):
        if not folder.is_dir():
            print(f"[{corpus}] skipped: {what} folder not found: {folder}")
            skipped.append({"corpus": corpus, "file": "", "reason": f"{what} folder not found: {folder}"})
            return []

    by_rel, by_stem = index_audio(recordings)
    rttm_files = sorted(rttm_dir.rglob("*.rttm"))
    name_counts = collections.Counter(p.stem for p in rttm_files)
    used_audio: dict[Path, str] = {}
    items = []
    for rttm in rttm_files:
        rel = rttm.relative_to(rttm_dir).with_suffix("").as_posix()

        def skip(reason):
            skipped.append({"corpus": corpus, "file": rel, "reason": reason})

        segments = [s for s in load_rttm(rttm) if s.label in CLASSES and s.duration > 0]
        if not segments:
            skip("no KCHI/OCH/MAL/FEM segments in the RTTM")
            continue
        cha = (transcripts / rel).with_suffix(".cha")
        if not cha.exists():
            skip("matching .cha transcript not found")
            continue
        coverage, cha_intervals = read_cha_timing(cha)
        if coverage < filters["min_bullet_coverage"]:
            skip(f"only {coverage:.0%} of utterances have time bullets")
            continue
        # Speakers mapped to SIL (or missing from the speaker map) are real speech that the
        # RTTM leaves out; too much of that would teach the model that speech is silence.
        timed = union_duration(cha_intervals)
        labeled = union_duration([(s.start, s.end) for s in segments])
        labeled_share = labeled / timed if timed > 0 else 0.0
        if labeled_share < filters.get("min_labeled_share", 0.0):
            skip(f"only {labeled_share:.0%} of timed speech has a KCHI/OCH/MAL/FEM label")
            continue
        audio, reason = find_audio(rel, by_rel, by_stem, name_counts[Path(rel).name] == 1)
        if audio is None:
            skip(reason)
            continue
        if audio in used_audio:  # never put one recording in the dataset twice
            skip(f"recording already used for {used_audio[audio]}")
            continue
        used_audio[audio] = rel

        item = Item(corpus, rel, make_uri(corpus, rel), session_group(corpus, rel),
                    audio, rttm, cha, coverage, segments, labeled_share=labeled_share)
        if filters["crop_to_annotations"]:
            pad = filters["crop_padding_s"]
            item.crop_start = max(0.0, min(s.start for s in segments) - pad)
            item.crop_end = max(s.end for s in segments) + pad
            item.duration = item.crop_end - item.crop_start
            if item.duration < filters["min_duration_s"]:
                skip(f"transcribed part is only {item.duration:.1f} s long")
                continue
        else:
            # Real length is only known after conversion; the last segment end is a lower bound.
            item.duration = max(s.end for s in segments)
        items.append(item)

    print(f"[{corpus}] {len(items)} recordings usable")
    return items


def assign_splits(items: list[Item], fractions: dict, seed: int) -> None:
    """Split each corpus separately, by session group, using scikit-learn."""
    by_corpus = collections.defaultdict(list)
    for item in items:
        by_corpus[item.corpus].append(item)

    for corpus, corpus_items in by_corpus.items():
        groups = np.array([item.group for item in corpus_items])
        n_groups = len(set(groups))
        if n_groups < 3:
            print(f"[{corpus}] only {n_groups} session(s): all go to train")
            for item in corpus_items:
                item.split = "train"
            continue

        # First split: train vs the rest. Integer sizes count sessions, not files.
        n_train = min(max(1, round(fractions["train"] * n_groups)), n_groups - 1)
        idx = np.arange(len(corpus_items))
        first = GroupShuffleSplit(n_splits=1, train_size=n_train, random_state=seed)
        train_idx, rest_idx = next(first.split(idx, groups=groups))
        for i in train_idx:
            corpus_items[i].split = "train"

        # Second split: the rest into val and test.
        rest_groups = groups[rest_idx]
        n_rest = len(set(rest_groups))
        val_share = fractions["val"] / (fractions["val"] + fractions["test"])
        n_val = min(round(val_share * n_rest), n_rest - 1)
        if n_val < 1:
            for i in rest_idx:
                corpus_items[i].split = "test"
            print(f"[{corpus}] too few sessions for a validation set: rest goes to test")
            continue
        second = GroupShuffleSplit(n_splits=1, train_size=n_val, random_state=seed)
        val_pos, test_pos = next(second.split(rest_idx, groups=rest_groups))
        for pos in val_pos:
            corpus_items[rest_idx[pos]].split = "val"
        for pos in test_pos:
            corpus_items[rest_idx[pos]].split = "test"


def convert_audio(item: Item, out_wav: Path, ffmpeg: str) -> float:
    """Cut and convert one recording to 16 kHz mono WAV; returns its duration in seconds."""
    tmp = out_wav.with_name(out_wav.stem + ".tmp.wav")
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if item.crop_start > 0:
        cmd += ["-ss", f"{item.crop_start:.3f}"]
    cmd += ["-i", str(item.audio)]
    if item.crop_end is not None:
        cmd += ["-t", f"{item.crop_end - item.crop_start:.3f}"]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(result.stderr.strip() or f"ffmpeg exited with {result.returncode}")
    os.replace(tmp, out_wav)
    return wav_duration(out_wav)


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def write_rttm(item: Item, out_rttm: Path) -> None:
    """Shift segments to the cut audio, clip them to its length, and recount speech."""
    item.speech = {label: 0.0 for label in CLASSES}
    lines = []
    for seg in sorted(item.segments, key=lambda s: s.start):
        start = max(0.0, seg.start - item.crop_start)
        end = min(item.duration, seg.end - item.crop_start)
        if end - start < 0.001:
            continue
        item.speech[seg.label] += end - start
        lines.append(f"SPEAKER {item.uri} 1 {start:.3f} {end - start:.3f} <NA> <NA> {seg.label} <NA> <NA>\n")
    if out_rttm is not None:
        out_rttm.write_text("".join(lines))


def write_reports(output: Path, items: list[Item], skipped: list, dry_run: bool) -> str:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["uri", "corpus", "split", "session", "audio_s", "bullet_coverage", "labeled_share",
                         *[f"{c}_s" for c in CLASSES], "crop_start_s", "source_audio", "source_rttm"])
        for it in sorted(items, key=lambda i: (i.split, i.uri)):
            writer.writerow([it.uri, it.corpus, it.split, it.group, f"{it.duration:.2f}",
                             f"{it.coverage:.3f}", f"{it.labeled_share:.3f}",
                             *[f"{it.speech.get(c, 0):.2f}" for c in CLASSES],
                             f"{it.crop_start:.3f}", it.audio, it.rttm])
    with (output / "skipped.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["corpus", "file", "reason"])
        writer.writeheader()
        writer.writerows(skipped)

    def hours(seconds):
        return f"{seconds / 3600:7.2f}"

    lines = [f"Fine-tuning dataset: {output}" + ("   (DRY RUN: no audio written)" if dry_run else ""), ""]
    lines.append(f"{'split':8} {'files':>6} {'audio h':>8} " + " ".join(f"{c + ' h':>7}" for c in CLASSES))
    for split in ("train", "val", "test", "all"):
        chosen = [it for it in items if split == "all" or it.split == split]
        lines.append(f"{split:8} {len(chosen):>6} {hours(sum(i.duration for i in chosen)):>8} "
                     + " ".join(hours(sum(i.speech.get(c, 0) for i in chosen)) for c in CLASSES))
    lines += ["", f"{'corpus':16} {'train':>6} {'val':>5} {'test':>5} {'audio h':>8}"]
    for corpus in sorted({it.corpus for it in items}):
        chosen = [it for it in items if it.corpus == corpus]
        counts = collections.Counter(it.split for it in chosen)
        lines.append(f"{corpus:16} {counts['train']:>6} {counts['val']:>5} {counts['test']:>5} "
                     f"{hours(sum(i.duration for i in chosen)):>8}")
    # Group similar reasons: drop the details after ":" and replace numbers with N.
    reasons = collections.Counter(re.sub(r"\d+(\.\d+)?%?", "N", s["reason"].split(":")[0]) for s in skipped)
    lines += ["", f"Skipped {len(skipped)} recordings (details in skipped.csv):"]
    lines += [f"  {n:>5}  {reason}" for reason, n in reasons.most_common()]
    summary = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build the VTC fine-tuning dataset.")
    parser.add_argument("config", type=Path, help="e.g. configs/finetune/dataset.toml")
    parser.add_argument("--dry-run", action="store_true", help="match files and report hours only")
    parser.add_argument("--overwrite", action="store_true", help="re-convert audio that already exists")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="path to the ffmpeg executable")
    args = parser.parse_args()

    os.umask(0o007)  # new files readable/writable by owner + group only, like the other scripts
    with args.config.open("rb") as f:
        cfg = tomllib.load(f)
    output = Path(cfg["output"])
    fractions = {k: float(cfg["split"][k]) for k in ("train", "val", "test")}
    if abs(sum(fractions.values()) - 1) > 1e-6:
        sys.exit(f"Split fractions must add up to 1, got {fractions}")
    if not args.dry_run and shutil.which(args.ffmpeg) is None:
        sys.exit(f"ffmpeg not found ('{args.ffmpeg}'). Load or install it, or pass --ffmpeg /path/to/ffmpeg.")

    skipped: list[dict] = []
    items: list[Item] = []
    for corpus_cfg in cfg["corpus_configs"]:
        items += collect_corpus(Path(corpus_cfg), cfg["filters"], skipped)
    if not items:
        sys.exit("No usable recordings found. Check skipped reasons above.")

    duplicates = [u for u, n in collections.Counter(i.uri for i in items).items() if n > 1]
    if duplicates:
        sys.exit(f"Two recordings would get the same uri: {duplicates[:5]}")

    assign_splits(items, fractions, int(cfg["split"]["seed"]))

    if args.dry_run:
        for item in items:
            write_rttm(item, None)  # only counts speech
    else:
        (output / "wav").mkdir(parents=True, exist_ok=True)
        (output / "rttm").mkdir(parents=True, exist_ok=True)
        kept = []
        for n, item in enumerate(items, 1):
            out_wav = output / "wav" / f"{item.uri}.wav"
            try:
                if out_wav.exists() and not args.overwrite:
                    item.duration = wav_duration(out_wav)
                else:
                    print(f"  [{n}/{len(items)}] {item.uri}", flush=True)
                    item.duration = convert_audio(item, out_wav, args.ffmpeg)
            except (RuntimeError, wave.Error, EOFError) as e:
                skipped.append({"corpus": item.corpus, "file": item.rel, "reason": f"audio conversion failed: {e}"})
                out_wav.unlink(missing_ok=True)
                continue
            if item.duration < cfg["filters"]["min_duration_s"]:
                skipped.append({"corpus": item.corpus, "file": item.rel,
                                "reason": f"converted audio is only {item.duration:.1f} s long"})
                continue
            write_rttm(item, output / "rttm" / f"{item.uri}.rttm")
            kept.append(item)
        items = kept
        for split in ("train", "val", "test"):
            uris = sorted(it.uri for it in items if it.split == split)
            (output / f"{split}.txt").write_text("".join(u + "\n" for u in uris))

    print("\n" + write_reports(output, items, skipped, args.dry_run))


if __name__ == "__main__":
    main()
