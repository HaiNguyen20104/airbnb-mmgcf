# -*- coding: utf-8 -*-
"""Adapter Amazon Video Games (5-core 2014) -> layout MMGCF.

Nguồn công khai (McAuley Lab / UCSD):
  - reviews_Video_Games_5.json.gz  (231.780 reviews)
  - meta_Video_Games.json.gz      (50.953 metadata, có imUrl)
  Tải tại https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/ (bản 2014 5-core;
  mirror snap.stanford.edu/data/amazon/productGraph/categoryFiles/).

Modalities: text (title/brand/category/description -> CLIP ViT-B/32 512-d)
và image (imUrl -> CLIP ViT-B/32 512-d). Không có audio/video.

Cách dùng:
    python src/datasets/prepare_amazon.py [--cold-frac 0.05] [--limit-items N]
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datasets.common import (  # noqa: E402
    BASE_DIR, apply_cold_items, kcore_filter, loo_split, remap_ids, save_bundle,
)

RAW = BASE_DIR / "data" / "raw" / "amazon"
IMG_DIR = RAW / "images"
OUT = BASE_DIR / "data" / "processed" / "amazon_video_games"
CLIP_NAME = "openai/clip-vit-base-patch32"
UA = {"User-Agent": "Mozilla/5.0"}


def load_metadata():
    rows = {}
    bad = 0
    with gzip.open(RAW / "meta_Video_Games.json.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                try:
                    rec = ast.literal_eval(line)
                except Exception:
                    bad += 1
                    continue
            asin = rec.get("asin")
            if not asin or asin in rows:
                continue
            rows[asin] = rec
    print(f"[Amazon] metadata: {len(rows):,} ASIN duy nhất (bad lines={bad})")
    return rows


def _text_of(rec):
    title = rec.get("title") or ""
    brand = rec.get("brand") or ""
    desc = rec.get("description") or ""
    if isinstance(desc, list):
        desc = " ".join(str(x) for x in desc)
    cats = rec.get("categories") or []
    cat = ""
    if cats and isinstance(cats[0], list):
        cat = " > ".join(str(x) for x in cats[0])
    text = f"{title} . {brand} . {cat} . {desc}".strip(" .")
    return text[:1200] if text else "amazon product"


def load_reviews(meta):
    keep = set(meta)
    rows = []
    with gzip.open(RAW / "reviews_Video_Games_5.json.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            u, a = r.get("reviewerID"), r.get("asin")
            if not u or not a or a not in keep:
                continue
            rows.append((u, a, int(r.get("unixReviewTime", 0))))
    df = pd.DataFrame(rows, columns=["user_id", "asin", "unixReviewTime"])
    print(f"[Amazon] reviews giữ lại: {len(df):,} | users={df.user_id.nunique():,} "
          f"items={df.asin.nunique():,}")
    return df


def download_images(asins, workers=24):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    todo = [a for a in asins if not (IMG_DIR / f"{a}.jpg").exists()]
    print(f"[Amazon] tải ảnh: {len(todo):,} cần tải / {len(asins):,} item")
    ok, fail = 0, 0

    def fetch(asin):
        url = meta[asin].get("imUrl")
        if not url:
            return asin, False
        try:
            r = requests.get(url, timeout=15, headers=UA, stream=True)
            if r.status_code != 200 or "image" not in r.headers.get("Content-Type", ""):
                return asin, False
            dest = IMG_DIR / f"{asin}.jpg"
            tmp = dest.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 15):
                    fh.write(chunk)
            with Image.open(tmp) as im:
                im.verify()
            tmp.replace(dest)
            return asin, True
        except Exception:
            return asin, False

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fetch, a) for a in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="images"):
            _, good = fut.result()
            ok += int(good)
            fail += int(not good)
    print(f"[Amazon] ảnh OK mới={ok:,} fail={fail:,} | tổng có ảnh="
          f"{sum((IMG_DIR / f'{a}.jpg').exists() for a in asins):,}/{len(asins):,}")
    return {a for a in asins if (IMG_DIR / f"{a}.jpg").exists()}


def encode_text(texts, device, batch=128):
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in tqdm(range(0, len(texts), batch), desc="clip-text"):
            inp = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=77, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            emb = model.get_text_features(**inp)
            # transformers >= 5.21 trả BaseModelOutputWithPooling với
            # pooler_output đã qua text_projection (512-d).
            if hasattr(emb, "pooler_output"):
                emb = emb.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(emb.cpu().numpy().astype(np.float32))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


def encode_images(paths, device, batch=96):
    proc = CLIPProcessor.from_pretrained(CLIP_NAME)
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in tqdm(range(0, len(paths), batch), desc="clip-image"):
            imgs = []
            for p in paths[i:i + batch]:
                try:
                    with Image.open(p) as im:
                        imgs.append(im.convert("RGB"))
                except Exception:
                    imgs.append(Image.new("RGB", (224, 224), (128, 128, 128)))
            inp = proc(images=imgs, return_tensors="pt")
            pix = inp["pixel_values"].to(device)
            emb = model.get_image_features(pixel_values=pix)
            if hasattr(emb, "pooler_output"):
                emb = emb.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(emb.cpu().numpy().astype(np.float32))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-frac", type=float, default=0.05)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--images-only", action="store_true",
                    help="chỉ tải ảnh (CPU) rồi thoát, encode sau")
    args = ap.parse_args()

    meta = load_metadata()
    reviews = load_reviews(meta)
    reviews = reviews.drop_duplicates(["user_id", "asin"], keep="last")
    reviews = reviews.rename(columns={"asin": "item_id"})

    # Lọc 5-core trước để giảm số ảnh cần tải.
    reviews = kcore_filter(reviews, args.min_count)
    candidates = sorted(reviews.item_id.unique())
    print(f"[Amazon] sau 5-core: {len(reviews):,} interactions | "
          f"{reviews.user_id.nunique():,} users | {len(candidates):,} items")

    valid = download_images(candidates, workers=args.workers)
    if args.images_only:
        print(f"[Amazon] --images-only: dừng sau khi tải ảnh "
              f"({len(valid):,}/{len(candidates):,} item có ảnh).")
        return
    reviews = reviews[reviews.item_id.isin(valid)]
    reviews = kcore_filter(reviews, args.min_count)
    print(f"[Amazon] sau khi yêu cầu ảnh + 5-core lại: {len(reviews):,} interactions | "
          f"{reviews.user_id.nunique():,} users | {reviews.item_id.nunique():,} items")

    # asin -> int id ổn định
    asins = sorted(reviews.item_id.unique())
    asin_to_int = {a: i for i, a in enumerate(asins)}
    int_to_asin = {i: a for a, i in asin_to_int.items()}
    reviews["item_id"] = reviews["item_id"].map(asin_to_int).astype(np.int64)

    train, val, test = loo_split(reviews, time_col="unixReviewTime")
    train, val, test, cold, removed = apply_cold_items(
        train, val, test, len(asins), args.cold_frac, seed=42)

    dummy = np.zeros((len(asins), 1), dtype=np.float32)
    train, val, test, _, _, users, items = remap_ids(
        train, val, test, {"dummy": dummy}, None, seed=42)
    print(f"[Amazon] split: users={len(users):,} items={len(items):,} "
          f"train={len(train):,} val={len(val):,} test={len(test):,} | cold holdout={removed}")
    print("[Amazon] cold test rows =",
          int(test.item_id.isin(set(int(x) for x in cold)).sum()))

    # Encode features theo đúng thứ tự item_idx cuối cùng.
    final_asins = [int_to_asin[int(i)] for i in items]
    texts = [_text_of(meta[a]) for a in final_asins]
    img_paths = [IMG_DIR / f"{a}.jpg" for a in final_asins]
    missing = sum(not p.exists() for p in img_paths)
    print(f"[Amazon] encode {len(texts):,} text + {len(img_paths):,} image "
          f"(missing image files={missing})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    text_feat = encode_text(texts, device)
    image_feat = encode_images(img_paths, device)
    print(f"[Amazon] encoded in {time.time() - t0:.0f}s | "
          f"text={text_feat.shape} image={image_feat.shape}")

    notes = (
        "Amazon Video Games 5-core (2014, McAuley/UCSD): implicit interactions "
        "(all reviews), 5-core filtered, text = title/brand/category/description "
        "encoded by CLIP ViT-B/32, image = imUrl cover encoded by CLIP ViT-B/32. "
        "No audio/video modalities. 5% cold items removed from train+val."
    )
    save_bundle(
        "amazon_video_games", train, val, test,
        {"text": text_feat, "image": image_feat}, None, users, items,
        source="Amazon Video Games 5-core (UCSD McAuley Lab)",
        notes=notes, out_root=OUT, cold_info=removed,
        extra_meta={"cold_frac": args.cold_frac, "image_missing": int(missing)},
    )


if __name__ == "__main__":
    main()
