# -*- coding: utf-8 -*-
"""
build_structural_features.py
============================
Phần D: đặc trưng cấu trúc cho item (chỉ Bangkok có metadata phong phú).

Sinh data/processed/bangkok/features/structural_features.npy, hàng i tương ứng
item_idx i (khớp item_mapping.parquet). Các nhóm:
  - giá (log), sức chứa/phòng/tối thiểu đêm (log)
  - vị trí: lat/lng chuẩn hoá + neighborhood one-hot (top 8)
  - loại phòng / property_type one-hot (top 8)
  - tiện nghi: multi-hot top 64 amenities
  - rating: review_scores_rating + 6 điểm con
  - cờ: superhost, instant_bookable, has_availability
  - quy mô host: log(host_listings_count), log(number_of_reviews)

Tất cả chuẩn hoá robust (median/IQR), clip [-5,5], không dùng nhãn tương lai.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
PROC = BASE / "data" / "processed" / "bangkok"
FEATURES = PROC / "features"


def _num(series):
    return pd.to_numeric(
        series.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce"
    )


def _amenities_list(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    if not isinstance(x, str):
        return []
    try:
        v = ast.literal_eval(x)
        return list(v) if isinstance(v, (list, tuple)) else []
    except Exception:
        return []


def main():
    listings = pd.read_parquet(PROC / "listings_final.parquet")
    mapping = pd.read_parquet(FEATURES / "item_mapping.parquet")
    df = mapping.merge(listings, left_on="listing_id", right_on="id", how="left")
    df = df.sort_values("item_idx").reset_index(drop=True)
    n = len(df)

    cols, names = [], []

    def add(name, values):
        v = np.asarray(values, dtype=np.float32).reshape(-1, 1)
        cols.append(v)
        names.append(name)

    # --- số ---
    price = _num(df.get("price"))
    add("log_price", np.log1p(price.clip(lower=0)))
    for col in ["accommodates", "bathrooms", "bedrooms", "beds",
                "minimum_nights", "availability_365", "number_of_reviews",
                "reviews_per_month", "host_listings_count"]:
        add(f"log_{col}", np.log1p(_num(df[col]).clip(lower=0)))

    # --- vị trí ---
    add("lat", _num(df["latitude"]))
    add("lng", _num(df["longitude"]))
    add("lat_sin", np.sin(np.radians(_num(df["latitude"]))))
    add("lng_cos", np.cos(np.radians(_num(df["longitude"]))))

    # --- one-hot ---
    for col, k in [("room_type", 8), ("property_type", 8),
                   ("neighbourhood_cleansed", 8)]:
        top = df[col].fillna("__NA__").value_counts().head(k).index.tolist()
        for v in top:
            add(f"{col}={v}", (df[col].fillna("__NA__") == v).astype(np.float32))

    # --- tiện nghi top 64 ---
    amen = df["amenities"].map(_amenities_list)
    from collections import Counter
    cnt = Counter(a for lst in amen for a in lst)
    top_amen = [a for a, _ in cnt.most_common(64)]
    for a in top_amen:
        add(f"amenity={a}", amen.map(lambda lst, a=a: float(a in lst)))

    # --- rating ---
    for col in ["review_scores_rating", "review_scores_accuracy",
                "review_scores_cleanliness", "review_scores_checkin",
                "review_scores_communication", "review_scores_location",
                "review_scores_value"]:
        add(col, _num(df[col]))

    # --- cờ ---
    for col in ["host_is_superhost", "instant_bookable", "has_availability"]:
        add(col, df[col].map({"t": 1.0, "f": 0.0}).fillna(0.0))

    x = np.concatenate(cols, axis=1)
    # chuẩn hoá robust theo cột
    med = np.nanmedian(x, axis=0)
    q1, q3 = np.nanpercentile(x, [25, 75], axis=0)
    iqr = np.where((q3 - q1) > 1e-6, q3 - q1, 1.0)
    x = (x - med) / iqr
    x = np.nan_to_num(x, nan=0.0, posinf=5.0, neginf=-5.0)
    x = np.clip(x, -5.0, 5.0).astype(np.float32)

    out = FEATURES / "structural_features.npy"
    np.save(out, x)
    meta = {
        "path": str(out.relative_to(BASE)),
        "shape": list(x.shape),
        "n_features": len(names),
        "names": names,
        "n_amenities": len(top_amen),
        "missing_rows": int((x.sum(axis=1) == 0).sum()),
    }
    (FEATURES / "structural_features_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[STRUCT] {out} shape={x.shape} features={len(names)} "
          f"missing_rows={meta['missing_rows']}")


if __name__ == "__main__":
    main()
