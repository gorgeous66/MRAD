"""Run a fixed V3 protocol across stream permutations from the repo root."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys


def summarize(paths, destination):
    groups = {}
    for path in paths:
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        base = {r["category"]: r for r in rows if r["variant"] == "F0_base"}
        for r in rows:
            for metric in r.keys() - {"category", "variant"}:
                key = (r["category"], r["variant"], metric)
                value = float(r[metric])
                delta = value - float(base[r["category"]][metric])
                groups.setdefault(key, []).append((value, delta))
    with destination.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "variant", "metric", "n", "mean", "sd", "delta_vs_F0", "delta_sd"])
        for key, data in sorted(groups.items()):
            if len(data) != len(paths):
                raise ValueError(f"Incomplete results for {key}")
            row = [*key, len(data)]
            for values in zip(*data):
                row.extend([statistics.mean(values), statistics.stdev(values) if len(values) > 1 else ""])
            writer.writerow(row)


def main(version=3):
    ap = argparse.ArgumentParser(description=f"Paired V{version} test streams")
    ap.add_argument("--dataset", required=True, help="MRAD dataset ID, e.g. mvtec, visa, MPDD, BTAD")
    ap.add_argument("--data_path", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5 if version == 4 else 3)))
    ap.add_argument("--category", nargs="+")
    ap.add_argument("--source_cache", choices=["visa", "mvtec"])
    ap.add_argument("--cache_dir", type=Path, default=Path("cache"))
    ap.add_argument("--checkpoint_path", type=Path)
    ap.add_argument("--clip_cache", type=Path, default=Path.home()/".cache/clip")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--config", type=Path, default=Path(f"configs/online_v{version}.json"))
    ap.add_argument("--metrics", choices=["image-level", "pixel-level", "image-pixel-level"],
                    default="image-pixel-level")
    for flag in ("no_pixel_aupro", "online_trace", "dry_run", f"only_v{version}"):
        ap.add_argument("--"+flag, action="store_true")
    a = ap.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        ap.error("Each seed must be unique")
    src = a.source_cache or {"mvtec": "visa", "visa": "mvtec"}.get(a.dataset)
    if src is None or src == a.dataset.lower():
        ap.error("Specify a distinct --source_cache for this target")
    ckpt = a.checkpoint_path or Path("checkpoints") / ("test_on_mvtec.pth" if src == "visa"
                                                      else "test_on_visa.pth")
    if not (a.data_path / "meta.json").is_file():
        ap.error(f"Missing test metadata: {a.data_path / 'meta.json'}")
    mode = {3: "exchange", 4: "recurrence"}[version]
    if json.loads(a.config.read_text()).get("mode") != mode:
        ap.error(f"Expected a V{version} {mode} config")
    for path in (ckpt, a.cache_dir / f"cache_model_{src}.pt",
                 a.cache_dir / f"cache_patch_model_{src}.pt", a.clip_cache / "ViT-L-14-336px.pt"):
        if not path.is_file():
            ap.error(f"Missing file: {path}")
    root = a.output
    if root.exists() and any(root.iterdir()):
        ap.error("Use an empty output directory for each experiment")
    common = [sys.executable, "test.py", "--online", "--online_config", str(a.config),
              "--dataset", a.dataset, "--data_path", str(a.data_path), "--source_cache", src,
              "--checkpoint_path", str(ckpt), "--cache_dir", str(a.cache_dir),
              "--clip_cache", str(a.clip_cache), "--device", a.device, "--metrics", a.metrics]
    if a.category:
        common += ["--category", *a.category]
    if not getattr(a, f"only_v{version}"):
        common.append("--online_ablation")
    if a.no_pixel_aupro:
        common.append("--no_pixel_aupro")
    if a.online_trace:
        common.append("--online_trace")
    paths = []
    for seed in a.seeds:
        folder = root / f"seed_{seed}"
        cmd = common + ["--seed", str(seed), "--save_path", str(folder)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)
            paths.append(folder / "paired_metrics.csv")
    if paths:
        summarize(paths, root / "summary.csv")


if __name__ == "__main__":
    main()
