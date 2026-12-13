"""Summarize every training run in runs/doclaynet/ from its results.csv.

Usage (from the cv-lab folder):
    uv run python phase2_compare_runs.py
    uv run python phase2_compare_runs.py --runs runs/doclaynet

For each run it prints how long training took, where the best epoch was, and two simple
warning signs: "still improving" (probably needs more epochs) and "overfitting"
(validation loss turned upward while training loss kept falling).
This uses the validation numbers logged DURING training. For the final comparison between
models use phase2_eval.py.
"""

import argparse
import csv
from pathlib import Path


def read_run(csv_path: Path) -> dict | None:
    with open(csv_path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    if not rows:
        return None

    cols = list(rows[0])
    map_col = next((c for c in cols if "mAP50-95" in c), None)
    map50_col = next((c for c in cols if "mAP50" in c and "95" not in c), None)
    time_col = next((c for c in cols if c.lower() == "time"), None)
    train_loss = [c for c in cols if c.startswith("train/") and "loss" in c]
    val_loss = [c for c in cols if c.startswith("val/") and "loss" in c]
    if map_col is None:
        return None

    def num(row, col):
        try:
            return float(row[col])
        except (KeyError, ValueError):
            return float("nan")

    map_series = [num(r, map_col) for r in rows]
    tl = [sum(num(r, c) for c in train_loss) for r in rows]
    vl = [sum(num(r, c) for c in val_loss) for r in rows]
    best = max(range(len(rows)), key=lambda i: map_series[i])
    best_val_loss = min(range(len(rows)), key=lambda i: vl[i]) if val_loss else None

    n = len(rows)
    total_min = num(rows[-1], time_col) / 60 if time_col else float("nan")

    notes = []
    last = n - 1
    # Still improving: the best epoch is at or near the end and the last epochs gained noticeably.
    if n >= 4 and best >= last - 1 and map_series[last] - map_series[max(last - 3, 0)] > 0.005:
        notes.append("still improving at the end: more epochs would likely help")
    # Overfitting: validation loss bottomed out well before the end while training loss kept falling.
    if (best_val_loss is not None and n >= 6 and best_val_loss <= last - 3
            and vl[last] > vl[best_val_loss] * 1.03 and tl[last] < tl[best_val_loss]):
        notes.append(f"possible overfitting: validation loss was lowest at epoch "
                     f"{int(num(rows[best_val_loss], 'epoch')) if 'epoch' in cols else best_val_loss + 1}")

    return {
        "epochs": n,
        "best_epoch": int(num(rows[best], "epoch")) if "epoch" in cols else best + 1,
        "best_map": map_series[best],
        "last_map": map_series[last],
        "map50": num(rows[best], map50_col) if map50_col else float("nan"),
        "train_loss": tl[last],
        "val_loss": vl[last] if val_loss else float("nan"),
        "minutes": total_min,
        "min_per_epoch": total_min / n if n else float("nan"),
        "notes": notes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", default="../runs/doclaynet/", help="folder that holds the run folders")
    args = ap.parse_args()

    summaries = {}
    for csv_path in sorted(Path(args.runs).glob("*/results.csv")):
        print(csv_path)
        s = read_run(csv_path)
        if s:
            summaries[csv_path.parent.name] = s
    if not summaries:
        raise SystemExit(f"No results.csv files found under {args.runs}/")

    width = max(10, *(len(n) for n in summaries)) + 2
    header = (f"{'run':<{width}}{'epochs':>7}{'best ep':>8}{'mAP50-95':>10}{'last':>8}"
              f"{'mAP50':>8}{'train loss':>12}{'val loss':>10}{'min':>7}{'min/ep':>8}")
    print(header)
    print("-" * len(header))
    for name, s in summaries.items():
        print(f"{name:<{width}}{s['epochs']:>7}{s['best_epoch']:>8}{s['best_map']:>10.3f}"
              f"{s['last_map']:>8.3f}{s['map50']:>8.3f}{s['train_loss']:>12.3f}"
              f"{s['val_loss']:>10.3f}{s['minutes']:>7.1f}{s['min_per_epoch']:>8.1f}")

    flagged = {n: s["notes"] for n, s in summaries.items() if s["notes"]}
    if flagged:
        print("\nWarning signs:")
        for name, notes in flagged.items():
            for note in notes:
                print(f"  {name}: {note}")
    print("\n(Loss columns are the sum of the logged loss terms. Compare them only between runs "
          "of the same model type.)")


if __name__ == "__main__":
    main()