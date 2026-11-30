# -*- coding: utf-8 -*-
"""Tổng hợp metrics của các dataset mở rộng -> CSV + Markdown.

Chỉ đọc results/datasets/<ds>/<run>/metrics.json do src/run_dataset.py sinh ra,
không tạo số liệu. Chạy lại sau mỗi đợt train:

    python src/datasets/collect_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
ROOT = BASE_DIR / "results" / "datasets"
DATASETS = ["microlens", "tiktok", "amazon_video_games"]


def fmt(x):
    return "—" if pd.isna(x) else f"{x:.4f}"


def main():
    rows = []
    for ds in DATASETS:
        ds_dir = ROOT / ds
        if not ds_dir.exists():
            continue
        for run_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            mp = run_dir / "metrics.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            s, dmeta = m["summary"], m["dataset_meta"]
            rows.append({
                "dataset": ds,
                "run": run_dir.name,
                "users": dmeta["num_users"],
                "items": dmeta["num_items"],
                "train_edges": dmeta["num_train"],
                "modalities": ("—" if not m["config"].get("multimodal", True)
                               else "+".join(m["config"]["modalities"])),
                "HR@10": s["hr@10"],
                "NDCG@10": s["ndcg@10"],
                "cold_HR@10": s["cold_hr@10"],
                "cold_NDCG@10": s["cold_ndcg@10"],
                "cold_rows": s["cold_n_users"],
                "cold_items_deg0": s["cold_items_degree0"],
                "best_epoch": m["best_epoch"],
                "wall_s": m["wall_time_s"],
            })
    if not rows:
        raise SystemExit("Chưa có metrics.json nào.")

    df = pd.DataFrame(rows).sort_values(["dataset", "run"])
    df.to_csv(ROOT / "summary.csv", index=False)

    lines = [
        "# Kết quả đa dataset (MMGCF, seed 42)",
        "",
        "HR@10/NDCG@10 trên toàn bộ test; Cold HR@10 = HR@10 trên các test row",
        "có item degree=0 trong train (item lạnh thật). `cold_rows` là số test row",
        "thuộc nhóm lạnh, không phải số item.",
        "",
        "| Dataset | Run | Users | Items | Train | Modalities | HR@10 | NDCG@10 | Cold HR@10 | Cold rows | Best ep | Wall (s) |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['run']} | {r['users']:,} | {r['items']:,} | "
            f"{r['train_edges']:,} | {r['modalities']} | {fmt(r['HR@10'])} | "
            f"{fmt(r['NDCG@10'])} | {fmt(r['cold_HR@10'])} | {r['cold_rows']} | "
            f"{r['best_epoch']} | {r['wall_s']:.0f} |"
        )

    # So sánh nhanh trong từng dataset
    lines += ["", "## So sánh trong từng dataset", ""]
    for ds, g in df.groupby("dataset"):
        by = {r["run"]: r for _, r in g.iterrows()}
        base = by.get("mmgcf")
        if base is None:
            continue
        parts = []
        for name, r in by.items():
            if name == "mmgcf":
                continue
            d_hr = r["HR@10"] - base["HR@10"]
            d_cold = (r["cold_HR@10"] - base["cold_HR@10"]
                      if pd.notna(r["cold_HR@10"]) and pd.notna(base["cold_HR@10"]) else None)
            txt = f"- `{name}`: ΔHR@10={d_hr:+.4f}"
            if d_cold is not None:
                txt += f", Δcold HR@10={d_cold:+.4f}"
            parts.append(txt)
        lines.append(f"**{ds}** (so với `mmgcf`)")
        lines += parts
        lines.append("")

    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
