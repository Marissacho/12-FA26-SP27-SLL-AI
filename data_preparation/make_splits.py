import argparse
import collections
import glob
import os
import random
import re
import sys
import wave

DATA_PATH = "/mnt/na1/eecs/srdesign/csar/data"
EXCLUDE = {"Hall", "HSLLD", "FauseyTrio"} 
SPLITS = ("train", "val", "test")
CLASSES = ("KCHI", "OCH", "FEM", "MAL")

def rttm_index(rttm_root):
    index = collections.defaultdict(list)
    for path in glob.glob(os.path.join(rttm_root, "**", "*.rttm"), recursive=True):
        if os.path.getsize(path) > 0:
            index[os.path.splitext(os.path.basename(path))[0]].append(path)
    return index


def match_rttm(wav_path, index):
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    candidates = index.get(stem, [])
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    wav_folder = os.path.basename(os.path.dirname(wav_path))
    same_folder = [p for p in candidates if os.path.basename(os.path.dirname(p)) == wav_folder]
    return same_folder[0] if len(same_folder) == 1 else "ambiguous"


def class_hours(rttm_path):
    hours = collections.Counter()
    with open(rttm_path) as f:
        for line in f:
            fields = line.split()
            if len(fields) >= 10 and fields[0] == "SPEAKER":
                hours[fields[-3]] += float(fields[-6]) / 3600
    return hours


def make_uri(corpus, rel):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", f"{corpus}_{rel}")


def session_group(corpus, rel):
    folder, name = os.path.split(rel)
    session = re.sub(r"[a-z]$", "", name)
    return f"{corpus}/{folder}/{session}"


def load_corpus(root, corpus, problems):
    recordings_dir = os.path.join(root, "raw", corpus, "recordings")
    index = rttm_index(os.path.join(root, "processed", corpus, "rttm"))
    recs = []
    for wav_path in sorted(glob.glob(os.path.join(recordings_dir, "**", "*.wav"), recursive=True)):
        rttm = match_rttm(wav_path, index)
        if rttm is None:
            continue
        if rttm == "ambiguous":
            problems.append(f"{wav_path}: matches more than one RTTM, skipped")
            continue
        try:
            with wave.open(wav_path) as w:
                hours = w.getnframes() / w.getframerate() / 3600
        except (wave.Error, EOFError, OSError):
            problems.append(f"{wav_path}: couldn't read the WAV header, skipped")
            continue
        rel = os.path.splitext(os.path.relpath(wav_path, recordings_dir))[0].replace(os.sep, "/")
        recs.append({
            "corpus": corpus,
            "uri": make_uri(corpus, rel),
            "group": session_group(corpus, rel),
            "hours": hours,
            "classes": class_hours(rttm),
        })
    return recs


# --- Splitting ---------------------------------------------------------------------------------

def split_corpus(recs, ratios, seed):
    groups = collections.defaultdict(list)
    for r in recs:
        groups[r["group"]].append(r)
    order = sorted(groups)  # fixed order before shuffling
    random.Random(seed).shuffle(order)

    total = sum(r["hours"] for r in recs)
    targets = {s: ratio * total for s, ratio in zip(SPLITS, ratios)}
    hours = dict.fromkeys(SPLITS, 0.0)
    assigned = {s: [] for s in SPLITS}

    for g in order:
        # give it to the split that is furthest below its target, relative to that target
        s = max(SPLITS, key=lambda s: (targets[s] - hours[s]) / targets[s] if targets[s] else -1)
        assigned[s].append(g)
        hours[s] += sum(r["hours"] for r in groups[g])

    for s in ("val", "test"):
        if not assigned[s] and len(assigned["train"]) > 1 and targets[s] > 0:
            shortest = min(assigned["train"], key=lambda g: sum(r["hours"] for r in groups[g]))
            assigned["train"].remove(shortest)
            assigned[s].append(shortest)

    for s in SPLITS:
        for g in assigned[s]:
            for r in groups[g]:
                r["split"] = s

def print_summary(all_recs, corpora):
    header = f"{'corpus':16} {'split':6} {'files':>5} {'hours':>8} {'%hrs':>5}  " + \
             " ".join(f"{c:>7}" for c in CLASSES)
    print(header)
    print("-" * len(header))
    for corpus in corpora + ["TOTAL"]:
        recs = all_recs if corpus == "TOTAL" else [r for r in all_recs if r["corpus"] == corpus]
        total = sum(r["hours"] for r in recs) or 1
        for s in SPLITS:
            part = [r for r in recs if r["split"] == s]
            h = sum(r["hours"] for r in part)
            cls = collections.Counter()
            for r in part:
                cls.update(r["classes"])
            name = corpus if s == "train" else ""
            print(f"{name:16} {s:6} {len(part):>5} {h:>8.1f} {100 * h / total:>4.0f}%  " +
                  " ".join(f"{cls[c]:>7.1f}" for c in CLASSES))
        print()
    print("Class columns are hours of labeled speech. Check KCHI and OCH aren't nearly empty in")
    print("val or test for any corpus; if they are, try another --seed before training anything.")


def main():
    p = argparse.ArgumentParser(description="Write train.txt, val.txt and test.txt, split by hours per corpus.")
    p.add_argument("corpora", nargs="*", help="corpora to split (default: all with audio and RTTMs)")
    p.add_argument("--data", default=DATA_PATH, help="folder holding raw/ and processed/")
    p.add_argument("--out", default=None, help="where to write the .txt files (default: --data)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = p.parse_args()
    out = args.out or args.data

    if abs(sum(args.ratios) - 1) > 1e-6:
        sys.exit("--ratios must add up to 1")
    raw = os.path.join(args.data, "raw")
    if not os.path.isdir(raw):
        sys.exit(f"Folder not found: {raw}")

    existing = [f"{s}.txt" for s in SPLITS if os.path.exists(os.path.join(out, f"{s}.txt"))]
    if existing and not args.force:
        sys.exit(f"{', '.join(existing)} already in {out}/. "
                 "Pass --force to overwrite (this changes the test set).")

    corpora = args.corpora or sorted(
        c for c in os.listdir(raw)
        if c not in EXCLUDE and os.path.isdir(os.path.join(args.data, "processed", c, "rttm"))
    )

    all_recs, problems, kept = [], [], []
    for corpus in corpora:
        recs = load_corpus(args.data, corpus, problems)
        if not recs:
            problems.append(f"{corpus}: no recordings with a matching non-empty RTTM, skipped")
            continue
        if len({r['group'] for r in recs}) < 3:
            problems.append(f"{corpus}: fewer than 3 sessions, so not every split gets one")
        split_corpus(recs, args.ratios, args.seed)
        all_recs.extend(recs)
        kept.append(corpus)

    if not all_recs:
        sys.exit("Nothing to split.")
    dupes = [u for u, n in collections.Counter(r["uri"] for r in all_recs).items() if n > 1]
    if dupes:
        sys.exit(f"Two recordings would get the same name: {dupes[:5]}")

    os.makedirs(out, exist_ok=True)
    old_umask = os.umask(0o007)  # readable/writable by the team group only
    for s in SPLITS:
        with open(os.path.join(out, f"{s}.txt"), "w") as f:
            f.writelines(r["uri"] + "\n" for r in sorted(all_recs, key=lambda r: r["uri"]) if r["split"] == s)
    os.umask(old_umask)

    counts = collections.Counter(r["split"] for r in all_recs)
    print(f"Seed {args.seed}, target {'/'.join(f'{r:g}' for r in args.ratios)} by hours. Wrote "
          + ", ".join(f"{s}.txt ({counts[s]})" for s in SPLITS) + f" to {out}/\n")
    print_summary(all_recs, kept)
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for msg in problems:
            print("  " + msg)


if __name__ == "__main__":
    main()