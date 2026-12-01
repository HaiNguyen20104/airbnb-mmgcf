# -*- coding: utf-8 -*-
"""
partd_driver.py
===============
Chạy thí nghiệm Phần D: quét lambda, so sánh 5 seed, ablation từng hướng.

Chỉ gọi src/run_dataset.py qua subprocess (mỗi run độc lập, tránh rò rỉ bộ nhớ).
Kết quả nằm ở results/datasets/<dataset>/<run>_D_*; log ở results/partd/.

Cách dùng:
    python src/experiments/partd_driver.py --stage sweep
    python src/experiments/partd_driver.py --stage main
    python src/experiments/partd_driver.py --stage micro
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
PY = sys.executable
RUNNER = BASE / "src" / "run_dataset.py"
OUT = BASE / "results" / "partd"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "bangkok": dict(epochs=150, eval=1, patience=12, batch=1024,
                    modalities="text,image"),
    "tiktok": dict(epochs=120, eval=10, patience=4, batch=256, modalities=""),
    "amazon_video_games": dict(epochs=50, eval=10, patience=3, batch=2048,
                               modalities=""),
    "microlens": dict(epochs=50, eval=10, patience=3, batch=2048, modalities=""),
}
SEEDS = [42, 0, 1, 2, 3]
LAMS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "driver.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(ds, run_name, seed, tag, lam=0.01, extra=None, force=False):
    spec = DATASETS[ds]
    cmd = [
        PY, str(RUNNER), "--dataset", ds, "--runs", run_name,
        "--seed", str(seed), "--tag", tag,
        "--epochs", str(spec["epochs"]), "--eval-every", str(spec["eval"]),
        "--patience", str(spec["patience"]), "--batch-size", str(spec["batch"]),
        "--lambda-contrast", str(lam),
    ]
    if spec["modalities"]:
        cmd += ["--modalities", spec["modalities"]]
    if extra:
        cmd += extra
    if force:
        cmd += ["--force"]
    t0 = time.time()
    log(f"RUN {ds} {run_name} seed={seed} tag={tag} lam={lam} {' '.join(extra or [])}")
    proc = subprocess.run(cmd, cwd=str(BASE), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    dur = time.time() - t0
    with open(OUT / "runs.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {' '.join(cmd)}\n")
        f.write(proc.stdout or "")
        f.write(proc.stderr or "")
    if proc.returncode != 0:
        log(f"FAIL {ds} {run_name} seed={seed} ({dur:.0f}s) rc={proc.returncode}")
        return None
    mpath = BASE / "results" / "datasets" / ds / f"{run_name}{tag}" / "metrics.json"
    if not mpath.exists():
        log(f"FAIL(no metrics) {ds} {run_name} {tag}")
        return None
    m = json.loads(mpath.read_text(encoding="utf-8"))
    val = m.get("val") or {}
    log(f"OK {ds} {run_name} s{seed} valNDCG={val.get('ndcg@10')} "
        f"HR={m['summary']['hr@10']:.4f} cold={m['summary']['cold_hr@10']} ({dur:.0f}s)")
    return m


def select_lambda():
    chosen = {}
    for ds in ("bangkok", "tiktok", "amazon_video_games"):
        best = (-1.0, 0.01)
        for lam in LAMS:
            tag = f"_Dsweep_lam{lam}"
            p = BASE / "results" / "datasets" / ds / f"mmgcf{tag}" / "metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            v = (m.get("val") or {}).get("ndcg@10") or -1.0
            if v > best[0]:
                best = (float(v), lam)
        chosen[ds] = best[1]
        log(f"SELECT {ds}: lambda={best[1]} (val NDCG@10={best[0]:.4f})")
    (OUT / "selected_lambda.json").write_text(json.dumps(chosen, indent=2),
                                              encoding="utf-8")
    return chosen


def stage_sweep(ds_list):
    for ds in ds_list:
        for lam in LAMS:
            run(ds, "mmgcf", 42, f"_Dsweep_lam{lam}", lam=lam)


MAIN_RUNS = ["lightgcn", "mmgcf", "mmgcf_orig", "vbpr", "simgcl", "coldcc",
             "mmgcf_adaptive", "mmgcf_knn", "mmgcf_full"]
ABL_RUNS = ["mmgcf_iddrop", "mmgcf_moddrop", "mmgcf_hardneg", "mmgcf_noclean"]


def stage_main(ds_list):
    chosen = json.loads((OUT / "selected_lambda.json").read_text(encoding="utf-8"))
    for ds in ds_list:
        lam = chosen.get(ds, 0.01)
        for run_name in MAIN_RUNS:
            for seed in SEEDS:
                run(ds, run_name, seed, f"_D_s{seed}", lam=lam)
        # Ablation cơ chế: 5 seed ở Bangkok/TikTok (rẻ), 3 seed ở Amazon (đắt).
        abl_seeds = SEEDS if ds != "amazon_video_games" else [42, 0, 1]
        for run_name in ABL_RUNS:
            for seed in abl_seeds:
                extra = ["--no-feature-clean"] if run_name == "mmgcf_noclean" else None
                run(ds, run_name, seed, f"_D_s{seed}", lam=lam, extra=extra)
        if ds == "bangkok":
            for seed in SEEDS:
                run(ds, "mmgcf_struct", seed, f"_D_s{seed}", lam=lam,
                    extra=["--structural"])


def stage_micro(seeds=(42, 0, 1)):
    chosen = json.loads((OUT / "selected_lambda.json").read_text(encoding="utf-8"))
    lam = chosen.get("microlens", 0.05)
    for run_name in ["lightgcn", "mmgcf", "mmgcf_adaptive", "mmgcf_knn",
                     "mmgcf_full"]:
        for seed in seeds:
            run("microlens", run_name, seed, f"_D_s{seed}", lam=lam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["sweep", "select", "main", "micro", "all"])
    ap.add_argument("--datasets", default="bangkok,tiktok,amazon_video_games")
    args = ap.parse_args()
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.stage in ("sweep", "all"):
        stage_sweep(ds_list)
    if args.stage in ("select", "all"):
        select_lambda()
    if args.stage in ("main", "all"):
        stage_main(ds_list)
    if args.stage == "micro":
        stage_micro()


if __name__ == "__main__":
    main()
