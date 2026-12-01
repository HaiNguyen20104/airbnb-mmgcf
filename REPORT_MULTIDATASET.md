# Báo cáo mở rộng đa dataset — MMGCF trên MicroLens, TikTok (MMGCN) và Amazon

Tài liệu này bổ sung cho `REPORT.md` (báo cáo Bangkok gốc). Mục tiêu: chạy **đúng
7 bước pipeline MMGCF** trên các bộ dữ liệu mới, **không thay thuật toán**, và chỉ
đánh giá bằng **3 chỉ số có ý nghĩa**:

> **Phần D (cải tiến có kiểm chứng 5 seed, ablation từng hướng) nằm ở
> [`REPORT_PARTD.md`](REPORT_PARTD.md).** Các số liệu trong file hiện tại là
> baseline 1 seed của phần mở rộng đa dataset; phần D mới là so sánh công bằng
> nhiều seed và các cải tiến.

- **HR@10** — tỉ lệ user có item đúng nằm trong top-10.
- **NDCG@10** — chất lượng thứ hạng của item đúng trong top-10.
- **Cold HR@10** — HR@10 riêng trên các test row mà item **không có cạnh nào
  trong train** (degree = 0). Đây là chỉ số đo trực tiếp năng lực cold-start.

Mọi con số dưới đây lấy từ `results/datasets/<dataset>/<run>/metrics.json` do
`src/run_dataset.py` sinh ra, tổng hợp lại bằng `src/datasets/collect_results.py`
(`results/datasets/summary.csv` và `summary.md`). Không có số liệu mô phỏng.

---

## 1. Hiện trạng dữ liệu — cái gì lấy được, cái gì không

| Dataset | Nguồn thực tế | Quy mô dùng | Modality có feature | Ghi chú trung thực |
|---|---|---|---|---|
| **MicroLens-100k** | `recsys.westlake.edu.cn`, gói `extracted_modality_features.zip` (717 MB) + `MicroLens-100k_pairs.tsv` | 100.000 user / 19.738 item / 719.405 tương tác; sau 5-core còn **98.126 user / 17.005 item / 705.174 tương tác** | **text** (BGE-M3, 1024-d), **image** (CLIP-RN50, 1024-d), **video** (VideoMAE, 768-d) | **Không có audio**: gói feature chính thức chỉ phát hành text/image/video. Audio chỉ tồn tại dưới dạng file thô trong 100k video (không tải/encode nổi trong phạm vi đồ án). Vì vậy MicroLens đạt **3/4 modality**, không phải 4/4. |
| **TikTok (MMGCN)** | `iLearn-Lab/MM19-MMGCN`, toy sample công khai (`dataset_sample`) | 100 user / 1.651 item / 2.089 cặp duy nhất; sau LOO còn 82 user / 1.481 item | **video** 128-d, **audio** 128-d, **text** 128-d (SVD của BoW 12.950 chiều) | Đây là **toy sample**, không phải bản đầy đủ 36.656 user / 76.085 item (bản đầy đủ bị giới hạn bản quyền, không tải công khai được). Mọi so sánh TikTok chỉ mang tính **smoke test định hướng**, không đủ mẫu để kết luận thống kê. |
| **Amazon Video Games 5-core** | UCSD McAuley Lab: `reviews_Video_Games_5.json.gz` (113 MB) + `meta_Video_Games.json.gz` (23,6 MB) + ảnh `imUrl` | 24.303 user / 10.672 item / 231.780 review; loại item không tải được ảnh + 5-core lại còn 23.972 user / 10.543 item / 228.968 review; sau cold holdout + remap: **23.971 user / 10.352 item / 170.564 train edge** | **text** 512-d (CLIP ViT-B/32 trên title/brand/category/description), **image** 512-d (CLIP ViT-B/32 trên ảnh bìa) | Tải được **10.593/10.672 ảnh (99,3%)**; 79 item thiếu ảnh bị **loại khỏi dataset** (không bịa vector), nên 100% item giữ lại đều có ảnh thật. Không có audio/video — đúng bản chất dữ liệu Amazon. |
| **Yelp** | — | **Không dùng** | — | Yelp bắt buộc người dùng đăng nhập và **chấp nhận điều khoản thủ công** trên website; không thể tự động hoá trong môi trường này. Đã thay bằng Amazon để đại diện cho nhóm "text + image, miền sản phẩm". |

### Vì sao không có audio MicroLens?

- Gói `extracted_modality_features.zip` (đã tải và liệt kê toàn bộ 6 file) chỉ có:
  `..._image_features_CLIPRN50.npy`, `..._title_en_text_features_BgeM3.npy`,
  `..._video_features_VideoMAE.npy` (kèm bản `.json` tương ứng).
- `MicroLens-Fairness-Dataset/audio_feat.npy` có tồn tại nhưng là **12.414 item
  của một tập con khác**, không khớp 19.738 item của MicroLens-100k → không thể
  ghép mà không bịa ánh xạ.
- File audio thô của 100k video nằm trong video gốc, dung lượng hàng trăm GB;
  không khả thi trong phạm vi đồ án và không cần thiết để chứng minh pipeline.

---

## 2. Ánh xạ 7 bước pipeline vào code và artifact từng dataset

Pipeline dùng lại **nguyên vẹn** `MMGCF` của Bangkok; phần mới chỉ là adapter dữ
liệu (`src/datasets/`) và runner (`src/run_dataset.py`). Không có bước nào được
"giả lập": mỗi bước đều để lại artifact kiểm tra được.

| Bước | Nội dung | Code | Artifact kiểm chứng |
|---|---|---|---|
| **1. Encode nội dung** | Text/image/audio/video → vector | MicroLens: feature chính thức (BGE-M3, CLIP-RN50, VideoMAE). TikTok: feature có sẵn + SVD cho text. Amazon: `CLIPModel` encode text & ảnh bìa | `data/processed/<ds>/features/*_features.npy` |
| **2. Project về 64-d** | Mỗi modality một `Linear(dim_m → 64)` | `MMGCF.host_proj` (đã sửa để nhận dim khác nhau: 1024/768/512/128) | log `Nạp modality '...': (N, dim)` trong `train.log` |
| **3. Fusion nội dung** | Attention fusion (MMGCF cải tiến) | `AttentionFusion` trong `src/model/mmgcf.py` | `content_view` (N, 64) dùng cho cold channel |
| **4. Lan truyền đồ thị** | LightGCN 2 layer trên `D^-1/2 A D^-1/2` | `src/model/lightgcn.py`, `norm_adj.pt` | `graph/graph_meta.json` (nnz, isolated) |
| **5. Combine ID + content** | α·graph + (1−α)·content | `MMGCF.get_embedding()` | `final_item` (N, 64) |
| **6. Train BPR + InfoNCE** | Negative sampling, early stop theo val NDCG@10 | `src/train/train.py` | `history.csv`, `best_epoch` |
| **7. Hồ sơ user p_u + score** | `p_u = normalize(mean(content_j, j∈train(u)))`; item lạnh được cộng `γ·cos(p_u, c_i)` với γ=0,5; chuẩn hoá cosine hai phía để cùng thang | `MMGCF.cold_channel_extras()` + `evaluate_ranking(extras=...)`; chấm lại bằng `src/datasets/eval_coldcc.py` | run `coldcc` (inference-only trên checkpoint `mmgcf`), `metrics.json` có `note` + `initialized_from` |

Bước 7 **chỉ chấm lại trên checkpoint `mmgcf`** (đúng thiết kế Bangkok: kênh
inference-time, không ảnh hưởng train) và dùng chuẩn hoá cosine để cùng thang
điểm. Run `mmgcf` là MMGCF đầy đủ không có kênh cold; run `lightgcn` là baseline
ID thuần (`multimodal=False`).

---

## 3. Giao thức dữ liệu

Áp dụng thống nhất cho cả 3 bộ (`src/datasets/common.py`):

1. **Lọc 5-core** lặp đến hội tụ (user và item đều ≥5 tương tác).
2. **Leave-one-out theo thời gian**: item cuối = test, áp chót = val, phần còn
   lại = train. Với TikTok toy không có timestamp đáng tin, dùng thứ tự ngẫu
   nhiên cố định seed 42 (ghi rõ trong meta).
3. **Cold holdout**: giữ nguyên test nhưng **xoá train+val** của một tỉ lệ item
   ngẫu nhiên (MicroLens 5%, TikTok 10%, Amazon 5%) → item đó trở thành degree-0
   thật trong train, chỉ còn content feature. Đây là cách đo cold-start không
   rò rỉ dữ liệu. Một phần item bị giữ lạnh không còn xuất hiện trong test nên
   rơi khỏi catalog; vì vậy `cold_items_degree0` (MicroLens 764, Amazon 366)
   nhỏ hơn số item đã giữ lạnh (987 và 527). Cột cold HR chỉ tính trên các item
   còn lại và thực sự degree-0.
4. **Đồ thị**: `norm_adj = D^-1/2 A D^-1/2` chỉ từ train; `edge_index` hai chiều;
   lưu `graph_meta.json`.
5. **Feature**: L2-normalize từng hàng sau khi align theo `item_idx`.

---

## 4. Kết quả

Tất cả run dùng seed 42, kiến trúc 2 layer / 64-d. `coldcc*` là **cùng checkpoint
`mmgcf`**, chỉ bật kênh cold-start lúc chấm điểm (inference-only, γ = 0,5) và
chuẩn hoá cosine để hai kênh cùng thang — không train lại, nên wall-time ~0–2 s.
Cột `Cold` chỉ tính trên các test row có item degree = 0 trong train.

| Dataset | Run | Modalities | HR@10 | NDCG@10 | Cold HR@10 | Cold hit/n |
|---|---|---:|---:|---:|---:|---:|
| **Amazon** | `mmgcf` | text+image | 0,0512 | 0,0254 | 0,0006 | 1/1676 |
| | `lightgcn` | – (ID only) | 0,0505 | 0,0249 | 0,0000 | 0/1676 |
| | `coldcc*` | text+image | 0,0395 | 0,0192 | **0,1122** | 188/1676 |
| **MicroLens** | `mmgcf` | text+image+video | 0,0215 | 0,0104 | 0,0047 | 30/6321 |
| | `lightgcn` | – (ID only) | 0,0230 | 0,0109 | 0,0000 | 0/6321 |
| | `coldcc*` | text+image+video | 0,0208 | 0,0100 | **0,1141** | 721/6321 |
| **TikTok** (toy) | `mmgcf` | video+audio+text | 0,0000 | 0,0000 | 0,0000 | 0/58 |
| | `lightgcn` | – (ID only) | 0,0122 | 0,0053 | 0,0000 | 0/58 |
| | `coldcc*` | video+audio+text | 0,0488 | 0,0212 | **0,0690** | 4/58 |
| | `mmgcf_video` | video | 0,0000 | 0,0000 | 0,0000 | 0/58 |
| | `mmgcf_audio` | audio | 0,0366 | 0,0282 | 0,0000 | 0/58 |
| | `mmgcf_text` | text (SVD) | 0,0122 | 0,0061 | 0,0000 | 0/58 |
| | `mmgcf_va` | video+audio | 0,0366 | 0,0236 | 0,0000 | 0/58 |

Quy mô: Amazon 23.971 user / 10.352 item / 170.564 train edge; MicroLens 98.126 /
17.005 / 484.553; TikTok 82 / 1.481 / 1.703. Bảng máy đọc: `results/datasets/
summary.csv`; bản Markdown: `results/datasets/summary.md`.

### Vì sao `coldcc*` phải chuẩn hoá cosine?

Kênh cold cộng `γ·cos(p_u, c_i)` vào cột item lạnh. Nếu cộng thẳng vào
dot-product, thang điểm lệch: checkpoint `mmgcf` có norm user ≈ 2,4 và item ≈ 3,0
(MicroLens), nên điểm gốc ≈ 7 còn kênh cos ≤ 0,5 → item lạnh gần như không bao
giờ lọt top-10. Đo trực tiếp: cold HR@10 chỉ **0,0047** (MicroLens), **0,0407**
(Amazon), **0,0000** (TikTok). Khi chuẩn hoá cosine cả hai phía (`cold_cos_eval`),
kênh cos trở nên tương đương thang với điểm gốc và cold HR@10 tăng lên
**0,1141 / 0,1122 / 0,0690**. Đây là bài học triển khai, không phải thay đổi
thuật toán: cùng một công thức `p_u`, chỉ khác cách cân thang lúc chấm điểm.

---

## 5. Đọc kết quả theo từng dataset

### 5.1. Amazon Video Games — text + image (2 modality)

- **Warm ranking:** MMGCF 0,0512 / 0,0254 vs LightGCN 0,0505 / 0,0249. MMGCF
  nhỉnh hơn cả HR lẫn NDCG (+0,7% và +2,0% tương đối), và val NDCG@10 ở epoch 50
  cũng cao hơn (0,0394 vs 0,0393; val HR 0,0797 vs 0,0779). Đây là dataset duy
  nhất trong ba bộ mà content **không** làm giảm warm ranking — hợp lý vì cả
  text lẫn image đều là CLIP 512-d, cùng không gian ngữ nghĩa, ít nhiễu.
- **Cold:** gần như toàn bộ item lạnh bị bỏ lỡ ở chế độ thường (1/1676 hit).
  `coldcc*` đạt **188/1676 = 11,2%**, gấp ~188 lần baseline. Đổi lại HR tổng
  giảm 0,0512 → 0,0395 (−23% tương đối) vì chấm cosine làm mất tín hiệu độ lớn
  (popularity) của dot-product. Đây là **trade-off có ý thức**, không phải
  "miễn phí": nếu catalog có nhiều item lạnh, bật coldcc; nếu chỉ cần warm, giữ
  dot-product.

### 5.2. MicroLens-100k — text + image + video (3/4 modality)

- **Warm ranking:** LightGCN 0,0230 / 0,0109 nhỉnh hơn MMGCF 0,0215 / 0,0104
  (+7% HR tương đối). Val NDCG@10 của cả hai vẫn tăng đến epoch 50 (MMGCF 0,0166;
  LightGCN 0,0209), nên đây là so sánh **tại cùng ngân sách 50 epoch**, không
  phải điểm hội tụ. Kết quả này nói rằng với 98k user và feature video thô
  (VideoMAE 768-d), attention fusion chưa khai thác được content tốt hơn ID
  thuần; cần tuning dài hơi hơn mới kết luận được content có lợi hay không.
- **Cold:** MMGCF có content nên vẫn đạt 30/6321 hit trong khi LightGCN = 0.
  `coldcc*` đạt **721/6321 = 11,4%**, gấp **24 lần** MMGCF, trong khi HR tổng
  gần như không đổi (0,0215 → 0,0208). Trên MicroLens, cold channel gần như
  được lợi mà không mất mát warm đáng kể — vì tỉ lệ cold row chỉ 6,4%.

### 5.3. TikTok (MMGCN toy sample) — video + audio + text

- **Cảnh báo:** 82 user, 58/82 test row là item lạnh tự nhiên. Một hit tương
  đương 1,2 điểm HR, nên mọi chênh lệch vài hit đều là nhiễu.
- **Warm:** MMGCF đủ 3 modality = 0 hit; LightGCN = 1 hit (0,0122). Ablation:
  audio-only 0,0366 / 0,0282 (3 hit), video+audio 0,0366 / 0,0236 (3 hit),
  text-only 0,0122 / 0,0061 (1 hit), video-only 0 hit. Audio là modality có
  tín hiệu nhất trên toy, nhưng full 3 modality lại kém hơn audio-only — dấu
  hiệu overfit/attention fusion không ổn định khi n = 82. **Không kết luận**
  MMGCF hơn/kém baseline từ bảng này; chỉ xác nhận pipeline 3 modality chạy
  đúng và audio/video/text đều được nạp đúng chiều.
- **Cold:** `coldcc*` đạt 4/58 hit (0,0690) so với 0/58 của MMGCF. Cơ chế
  `p_u` hoạt động, nhưng n quá nhỏ để suy rộng.

### 5.4. Tổng hợp

- **Điểm mạnh của pipeline mở rộng là cold-start (bước 7).** Cùng một công thức
  `p_u = normalize(mean(content của item trong train))`, cold HR@10 tăng từ
  0,0006 → 0,1122 (Amazon), 0,0047 → 0,1141 (MicroLens), 0 → 0,0690 (TikTok).
  Mức cold HR sau hiệu chỉnh khá đồng đều (~7–11%) dù catalog và modality khác
  nhau, cho thấy tín hiệu chính đến từ content profile chứ không phải ID.
- **Warm ranking: MMGCF ≈ LightGCN** trên hai bộ lớn (chênh 0,0007–0,0015 HR).
  Không có bằng chứng content giúp warm ranking ở ngân sách 50 epoch; trên
  Amazon MMGCF nhỉnh nhẹ, trên MicroLens LightGCN nhỉnh nhẹ. Đây là kết quả
  trung thực, không tô hồng: giá trị của MMGCF trong thí nghiệm này nằm ở
  cold-start và ở việc giữ nguyên được warm performance khi thêm content.
- **Chi phí của coldcc:** chấm cosine làm giảm warm HR 23% trên Amazon nhưng
  chỉ 3% trên MicroLens. Vì vậy nên báo cáo cold HR như một **chế độ phục vụ
  riêng** (khi catalog có item mới/lạnh), không trộn với warm HR để tuyên bố
  "tốt hơn toàn diện".

---

## 6. Hạn chế & tuyên bố trung thực

1. **Không phải mọi dataset đều đủ 4 modality.** MicroLens chỉ có 3/4 (thiếu
   audio); Amazon chỉ có 2 (text, image); TikTok toy có đủ 3 (video, audio,
   text) nhưng text là SVD của BoW chứ không phải raw text. Bảng kết quả ghi rõ
   cột `Modalities`, không gộp chung thành "4 modality".
2. **TikTok là toy sample 100 user**, không đại diện cho TikTok/MMGCN đầy đủ.
   Với 2.089 cặp tương tác / 1.651 item, phần lớn item chỉ xuất hiện 1 lần; sau
   leave-one-out, **58/82 test row có item degree=0** (item lạnh tự nhiên). Vì
   vậy HR@10 toàn bộ bị chi phối bởi cold-start, và chênh lệch vài hit là nhiễu.
   Kết quả TikTok chỉ dùng để kiểm tra pipeline 3 modality chạy đúng, **không
   dùng để kết luận MMGCF hơn/kém baseline**.
3. **MicroLens thiếu audio chính thức.** Đã kiểm tra toàn bộ 6 file trong gói
   `extracted_modality_features.zip`; không có file audio. Bộ
   `MicroLens-Fairness-Dataset` có `audio_feat.npy` nhưng cho 12.414 item khác,
   không khớp 19.738 item của MicroLens-100k. Không ghép bừa.
4. **Yelp không dùng được.** Yelp yêu cầu đăng nhập + chấp nhận điều khoản thủ
   công trên web, không thể tự động hoá; Amazon Video Games thay thế cho nhóm
   "text + image miền sản phẩm". Đây là thay thế có chủ ý, không phải Yelp.
5. **Amazon 2014 metadata thiếu title** (chỉ 4,4% dòng có title; 83,9% có
   description). Text feature vì vậy chủ yếu dựa trên category + description
   ngắn, tín hiệu yếu hơn image. Kết quả Amazon nên đọc là "image + text yếu",
   không phải "text giàu ngữ nghĩa".
6. **Ngân sách huấn luyện cố định 50 epoch** cho MicroLens/Amazon (TikTok 120
   epoch vì rất nhỏ). Val NDCG@10 vẫn tăng ở epoch 50 trên cả MicroLens (0,0166)
   và Amazon (0,0394), nên đây là **kết quả tại cùng ngân sách**, không phải
   điểm hội tụ tối ưu. Các run dùng cùng seed 42, cùng kiến trúc 2 layer / 64-d.
7. **Không chạy kiểm định thống kê đa seed cho dataset mới** (thời gian GPU hạn
   chế). Vì vậy chỉ báo cáo effect size + số mẫu. Riêng TikTok, coldcc đạt 4/58
   cold hit so với 0/58 của mmgcf; với 4 discordant pair, sign test một phía cho
   p ≈ 0,0625 — **không đủ ý nghĩa thống kê**, chỉ nên đọc là tín hiệu định hướng.
8. **`coldcc` là chế độ chấm điểm riêng, không phải warm reranker miễn phí.**
   Kênh cold dùng cosine nên warm HR thay đổi (giảm 23% tương đối trên Amazon,
   3% trên MicroLens, tăng trên TikTok vì 71% test row là lạnh). Vì vậy bảng kết
   quả tách `mmgcf` (warm, dot-product) và `coldcc` (cold-start mode, cosine +
   `γ·cos`); không so warm HR của `coldcc` với `mmgcf` như cùng một scorer.
9. **Cold HR của Amazon dựa trên 1.676 cold row nhưng baseline chỉ 1 hit.** Con
   số "gấp ~188 lần" là tỉ lệ trên nền cực nhỏ; nên đọc là 1/1676 → 188/1676.
10. **Không sửa thuật toán.** Thay đổi duy nhất trong `src/model/mmgcf.py` là
    cho `load_modality_features` nhận thư mục feature và cho mỗi modality một
    `Linear(dim_m → 64)` thay vì cứng 512→64. Loss BPR + InfoNCE, lan truyền
    LightGCN, attention fusion, cold channel `p_u` giữ nguyên như Bangkok.
    Phần mới chỉ là adapter dữ liệu, runner đa dataset và script chấm coldcc.

---

## 7. Cách tái lập

```bash
# 0) Tải raw (xem URL trong docstring từng adapter) rồi giải nén:
#    data/raw/microlens/{extracted_modality_features.zip,MicroLens-100k_pairs.tsv}
#    data/raw/tiktok/extracted/dataset_sample/tiktok/*
#    data/raw/amazon/{reviews_Video_Games_5.json.gz,meta_Video_Games.json.gz}

# 1) Chuẩn bị bundle (5-core, LOO, cold holdout, graph, feature)
python src/datasets/prepare_microlens.py
python src/datasets/prepare_tiktok.py
python src/datasets/prepare_amazon.py        # tải ảnh + CLIP encode (cần GPU)

# 2) Train + eval warm (HR@10, NDCG@10)
python src/run_dataset.py --dataset microlens --runs mmgcf,lightgcn \
    --epochs 50 --eval-every 10 --patience 3 --batch-size 2048
python src/run_dataset.py --dataset tiktok --runs mmgcf,lightgcn \
    --epochs 120 --eval-every 10 --patience 4 --batch-size 256
python src/run_dataset.py --dataset amazon_video_games --runs mmgcf,lightgcn \
    --epochs 50 --eval-every 10 --patience 3 --batch-size 2048

# 2b) Ablation modality TikTok (tuỳ chọn)
python src/run_dataset.py --dataset tiktok --runs mmgcf --modalities audio \
    --tag _audio --epochs 120 --eval-every 10 --patience 4 --batch-size 256

# 3) Bước 7: chấm lại checkpoint mmgcf với kênh cold-start (inference-only)
python src/datasets/eval_coldcc.py --dataset microlens --gamma 0.5 --cos-eval
python src/datasets/eval_coldcc.py --dataset tiktok --gamma 0.5 --cos-eval
python src/datasets/eval_coldcc.py --dataset amazon_video_games --gamma 0.5 --cos-eval

# 4) Tổng hợp bảng
python src/datasets/collect_results.py
```

Mọi run dùng seed 42. Kết quả ghi vào `results/datasets/<dataset>/<run>/`
(`metrics.json`, `history.csv`, `train.log`); `best_model.pt` bị `.gitignore`
vì nặng. Bảng tổng hợp: `results/datasets/summary.csv` / `summary.md`.
