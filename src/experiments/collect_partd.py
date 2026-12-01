# -*- coding: utf-8 -*-
"""
collect_partd.py
================
Tổng hợp kết quả Phần D: mean ± std qua các seed, kiểm định Welch so với baseline.

Xuất:
  results/partd/summary_partd.csv
  results/partd/summary_partd.md
  results/partd/tests_partd.csv
  results/partd/sweep_lambda.md
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "results" / "datasets"
OUT = BASE / "results" / "partd"
OUT.mkdir(parents=True, exist_ok=True)

SEED_RE = re.compile(r"^(?P<run>.+?)_D_s(?P<seed>\d+)$")
METRICS = {
    "hr@10": ("summary", "hr@10"),
    "ndcg@10": ("summary", "ndcg@10"),
    "cold_hr@10": ("summary", "cold_hr@10"),
    "cold_ndcg@10": ("summary", "cold_ndcg@10"),
    "n_params": ("summary", "n_params"),
    "infer_ms_per_user": ("summary", "infer_ms_per_user"),
}


def _get(m, key):
    section, field = METRICS[key]
    return (m.get(section) or {}).get(field)


def load_runs():
    rows = []
    for ds_dir in sorted(ROOT.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        for run_dir in sorted(ds_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            match = SEED_RE.match(run_dir.name)
            if not match:
                continue
            mp = run_dir / "metrics.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            cfg = m.get("config", {})
            row = {
                "dataset": ds,
                "run": match.group("run"),
                "seed": int(match.group("seed")),
                "best_epoch": m.get("best_epoch"),
                "wall_time_s": m.get("wall_time_s"),
                "modalities": "+".join(cfg.get("modalities", [])),
                "lambda_contrast": cfg.get("lambda_contrast"),
                "id_dropout": cfg.get("id_dropout"),
                "modality_dropout": cfg.get("modality_dropout"),
                "adaptive_beta": cfg.get("adaptive_beta"),
                "knn_graph": cfg.get("knn_graph"),
                "hard_negatives": cfg.get("hard_negatives"),
                "simgcl_noise": cfg.get("simgcl_noise"),
            }
            for k in METRICS:
                row[k] = _get(m, k)
            for bucket in ("cold(0)", "low(1-2)", "mid(3-10)", "head(>10)"):
                b = (m.get("stratified_test") or {}).get(bucket, {})
                row[f"{bucket}_hr@10"] = b.get("hr@10")
                row[f"{bucket}_ndcg@10"] = b.get("ndcg@10")
            hist = run_dir / "history.csv"
            if hist.exists():
                try:
                    h = pd.read_csv(hist)
                    row["s_per_epoch"] = float(h["time_s"].median())
                except Exception:
                    row["s_per_epoch"] = np.nan
            else:
                row["s_per_epoch"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    keys = ["dataset", "run"]
    agg = df.groupby(keys, dropna=False)
    out = []
    for (ds, run), g in agg:
        rec = {"dataset": ds, "run": run, "n_seeds": len(g)}
        for k in ["hr@10", "ndcg@10", "cold_hr@10", "cold_ndcg@10"]:
            vals = g[k].dropna().astype(float).values
            rec[f"{k}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            rec[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for k in ["n_params", "infer_ms_per_user"]:
            vals = g[k].dropna().astype(float).values
            rec[k] = float(np.mean(vals)) if len(vals) else np.nan
        rec["wall_time_s_mean"] = float(g["wall_time_s"].dropna().mean())
        rec["best_epoch_mean"] = float(g["best_epoch"].dropna().mean())
        rec["s_per_epoch_mean"] = float(g["s_per_epoch"].dropna().mean()) if "s_per_epoch" in g else np.nan
        out.append(rec)
    return pd.DataFrame(out).sort_values(["dataset", "run"]).reset_index(drop=True)


def welch_tests(df, baseline="mmgcf"):
    rows = []
    for ds, gds in df.groupby("dataset"):
        base = gds[gds["run"] == baseline]
        if base.empty:
            continue
        for run, g in gds.groupby("run"):
            if run == baseline:
                continue
            for k in ["hr@10", "ndcg@10", "cold_hr@10", "cold_ndcg@10"]:
                a = base[k].dropna().astype(float).values
                b = g[k].dropna().astype(float).values
                if len(a) < 2 or len(b) < 2:
                    continue
                t, p = stats.ttest_ind(b, a, equal_var=False)
                rows.append({
                    "dataset": ds, "run": run, "metric": k,
                    "mean_baseline": float(np.mean(a)),
                    "mean_run": float(np.mean(b)),
                    "delta": float(np.mean(b) - np.mean(a)),
                    "t": float(t), "p": float(p),
                    "significant_0.05": bool(p < 0.05),
                })
    return pd.DataFrame(rows)


def sweep_table():
    rows = []
    for ds_dir in sorted(ROOT.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        for run_dir in sorted(ds_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            m = re.match(r"^mmgcf_Dsweep_lam(?P<lam>[0-9.]+)$", run_dir.name)
            if not m:
                continue
            mp = run_dir / "metrics.json"
            if not mp.exists():
                continue
            d = json.loads(mp.read_text(encoding="utf-8"))
            rows.append({
                "dataset": ds, "lambda": float(m.group("lam")),
                "val_ndcg@10": (d.get("val") or {}).get("ndcg@10"),
                "hr@10": d["summary"]["hr@10"],
                "ndcg@10": d["summary"]["ndcg@10"],
                "cold_hr@10": d["summary"]["cold_hr@10"],
                "cold_ndcg@10": d["summary"]["cold_ndcg@10"],
            })
    return pd.DataFrame(rows).sort_values(["dataset", "lambda"])


def fmt(mean, std):
    if pd.isna(mean):
        return "—"
    return f"{mean:.4f} ± {std:.4f}"


def main():
    df = load_runs()
    # Bảng quét lambda luôn sinh được kể cả khi chưa có run 5 seed.
    sw = sweep_table()
    if not sw.empty:
        sw.to_csv(OUT / "sweep_lambda.csv", index=False)
        sl = ["# Quét lambda InfoNCE (1 seed, chọn theo Val NDCG@10)\n",
              "| Dataset | λ | Val NDCG@10 | HR@10 | NDCG@10 | Cold HR@10 |",
              "|---|---:|---:|---:|---:|---:|"]
        for _, r in sw.iterrows():
            v = r["val_ndcg@10"]
            sl.append(f"| {r['dataset']} | {r['lambda']} | "
                      f"{v if v is None else f'{v:.4f}'} | {r['hr@10']:.4f} | "
                      f"{r['ndcg@10']:.4f} | {r['cold_hr@10']} |")
        (OUT / "sweep_lambda.md").write_text("\n".join(sl) + "\n", encoding="utf-8")

    if df.empty:
        print("Chưa có run _D_s* nào.")
        return
    df.to_csv(OUT / "runs_partd.csv", index=False)
    summ = summarize(df)
    summ.to_csv(OUT / "summary_partd.csv", index=False)

    tests = welch_tests(df)
    if not tests.empty:
        tests.to_csv(OUT / "tests_partd.csv", index=False)

    # Markdown chính
    lines = ["# Phần D — tổng hợp kết quả (mean ± std qua seed)\n"]
    for ds in summ["dataset"].unique():
        s = summ[summ["dataset"] == ds]
        lines.append(f"\n## {ds}\n")
        lines.append("| Run | n | HR@10 | NDCG@10 | Cold HR@10 | Cold NDCG@10 | Params | ms/user |")
        lines.append("|---|---:|---|---|---|---|---:|---:|")
        for _, r in s.iterrows():
            lines.append(
                f"| {r['run']} | {int(r['n_seeds'])} | "
                f"{fmt(r['hr@10_mean'], r['hr@10_std'])} | "
                f"{fmt(r['ndcg@10_mean'], r['ndcg@10_std'])} | "
                f"{fmt(r['cold_hr@10_mean'], r['cold_hr@10_std'])} | "
                f"{fmt(r['cold_ndcg@10_mean'], r['cold_ndcg@10_std'])} | "
                f"{int(r['n_params']) if not pd.isna(r['n_params']) else '—'} | "
                f"{r['infer_ms_per_user']:.4f} |")
    if not tests.empty:
        lines.append("\n## Welch t-test so với `mmgcf` (cùng dataset)\n")
        lines.append("| Dataset | Run | Metric | Baseline | Run | Δ | p | p<0.05 |")
        lines.append("|---|---|---|---:|---:|---:|---:|:---:|")
        for _, r in tests.iterrows():
            lines.append(
                f"| {r['dataset']} | {r['run']} | {r['metric']} | "
                f"{r['mean_baseline']:.4f} | {r['mean_run']:.4f} | "
                f"{r['delta']:+.4f} | {r['p']:.2e} | "
                f"{'✅' if r['significant_0.05'] else '❌'} |")

    # Kết luận tự động: chỉ gọi "đạt" khi delta > 0 VÀ p < 0.05.
    if not tests.empty:
        lines.append("\n## Kết luận tự động (chỉ dựa trên số liệu)\n")
        lines.append("| Dataset | Run | All (HR+NDCG) | Cold (HR+NDCG) | Đạt cả All+Cold? |")
        lines.append("|---|---|:---:|:---:|:---:|")
        for (ds, run), g in tests.groupby(["dataset", "run"]):
            def ok(metric):
                r = g[g["metric"] == metric]
                if r.empty:
                    return False
                r = r.iloc[0]
                return bool(r["delta"] > 0 and r["p"] < 0.05)
            all_ok = ok("hr@10") and ok("ndcg@10")
            cold_ok = ok("cold_hr@10") and ok("cold_ndcg@10")
            lines.append(
                f"| {ds} | {run} | {'✅' if all_ok else '❌'} | "
                f"{'✅' if cold_ok else '❌'} | {'✅' if all_ok and cold_ok else '❌'} |")

    lines.append("\n## Chi phí (trung bình qua seed)\n")
    lines.append("| Dataset | Run | Params | s/epoch | Wall (s) | ms/user |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for _, r in summ.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['run']} | "
            f"{int(r['n_params']) if not pd.isna(r['n_params']) else '—'} | "
            f"{r['s_per_epoch_mean']:.2f} | {r['wall_time_s_mean']:.0f} | "
            f"{r['infer_ms_per_user']:.4f} |")
    (OUT / "summary_partd.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[OK] {OUT / 'summary_partd.md'} ({len(df)} runs)")


if __name__ == "__main__":
    main()
