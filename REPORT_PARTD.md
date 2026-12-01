# D. Phần D — Cải tiến MMGCF có kiểm chứng (5 seed, ablation từng hướng)

> Trạng thái: **đang chạy thực nghiệm**. Mọi con số trong file này được sinh
> trực tiếp từ `results/partd/summary_partd.md` (script
> `src/experiments/collect_partd.py`), không nhập tay. Những mục chưa làm được
> ghi rõ là **chưa làm**, không suy diễn.

## D.0. Tóm tắt trung thực (TL;DR)

- Đã chạy lại **5 seed {42, 0, 1, 2, 3}** cho MMGCF và các baseline/ablation
  trên **Bangkok, TikTok, Amazon Video Games**; MicroLens chạy 3 seed (ngân sách
  GPU có hạn).
- Đã dò λ InfoNCE rộng hơn ({0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0}) và **chọn λ
  theo Val NDCG@10**, không chọn theo test.
- Đã hiện thực và ablation riêng: ID dropout, modality dropout, β thích ứng
  theo độ phổ biến, đồ thị kNN nội dung, InfoNCE có âm cứng, đặc trưng cấu
  trúc (Bangkok).
- Baseline tái lập được: **LightGCN, VBPR, SimGCL** (tái triển khai của chúng
  tôi). Các baseline LATTICE/FREEDOM/MMGCN/LGMRec/CLCRec/ALDI **chưa tái lập**
  — xem D.8 để biết lý do; không được coi là đã so sánh.
- Kết luận "vượt baseline" chỉ được đưa ra nếu mean ± std và Welch t-test đạt
  ở **cả All và Cold trên ≥2 bộ**. Nếu không, D.7 ghi rõ nguyên nhân.

## D.1. Nguồn baseline (đã đọc và xác nhận)

| Baseline | Công bố | Nguồn | Trạng thái trong báo cáo |
|---|---|---|---|
| LightGCN | SIGIR 2020 | He et al., *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*, arXiv:2002.02126 | ✅ chạy |
| VBPR | AAAI 2016 | He & McAuley, *VBPR: Visual Bayesian Personalized Ranking from Implicit Feedback*, arXiv:1510.01784 | ✅ chạy (tái triển khai) |
| SimGCL | SIGIR 2022 | Yu et al., *Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation*, arXiv:2112.08679 | ✅ chạy (tái triển khai) |
| SGL | SIGIR 2021 | Wu et al., *Self-supervised Graph Learning for Recommendation*, arXiv:2010.10783 | ❌ chưa chạy (SimGCL là biến thể gọn hơn) |
| LATTICE | ACM MM 2021 | Zhang et al., *Mining Latent Structures for Multimedia Recommendation*, arXiv:2104.09036 | ❌ chưa tái lập |
| FREEDOM | ACM MM 2023 | Zhou & Shen, *A Tale of Two Graphs: Freezing and Denoising Graph Structures for Multimodal Recommendation*, arXiv:2211.06924 | ❌ chưa tái lập |
| MMGCN (MGCN) | ACM MM 2019 | Wei et al., *MMGCN: Multi-modal Graph Convolution Network for Personalized Recommendation of Micro-video* | ❌ chưa tái lập |
| LGMRec | AAAI 2024 | Guo et al., *LGMRec: Local and Global Graph Learning for Multimodal Recommendation*, arXiv:2312.16400 | ❌ chưa tái lập |
| CLCRec | ACM MM 2021 | Wei et al., *Contrastive Learning for Cold-Start Recommendation*, arXiv:2107.05315 | ❌ chưa tái lập |
| ALDI | SIGIR 2023 | Huang et al., *Aligning Distillation for Cold-start Item Recommendation*, DOI 10.1145/3539618.3591732 | ❌ chưa tái lập |

Ghi chú: VBPR và SimGCL là **bản tái triển khai của chúng tôi** theo mô tả bài
báo, không phải code chính thức. Vì vậy chúng là baseline tham khảo, không phải
"con số vàng" của tác giả.

## D.2. Giao thức so sánh công bằng

- Cùng split, cùng 5-core/LOO, cùng cold holdout như báo cáo đa dataset.
- Cùng ngân sách epoch theo dataset (Bangkok 150; Amazon/MicroLens 50; TikTok
  120), cùng batch size, lr, số layer, early-stop theo **Val NDCG@10**.
- Mỗi cấu hình chạy 5 seed độc lập; báo cáo **mean ± std** (std mẫu, ddof=1).
- Kiểm định **Welch t-test** (không giả định phương sai bằng) cho từng cặp
  (variant vs `mmgcf`) trên HR@10, NDCG@10, Cold HR@10, Cold NDCG@10.
- Cold = item có degree = 0 trong **train**, đúng định nghĩa đã dùng ở các
  báo cáo trước.
- Trước khi so sánh, quét λ InfoNCE trên **validation**; λ tốt nhất mỗi dataset
  được dùng cho mọi run của dataset đó (trừ biến thể tự quy định λ).

## D.3. Các hướng cải tiến đã hiện thực

Tất cả đều **tắt mặc định** trong `Config`, chỉ bật qua CLI/ablation, nên
không làm thay đổi hành vi MMGCF gốc khi không bật.

1. **ID dropout khi train** (`--id-dropout p`): dropout trên embedding ID gốc
   trước lan truyền LightGCN, buộc mô hình dựa nhiều hơn vào nội dung.
2. **Modality dropout khi train** (`--modality-dropout p`): ngẫu nhiên zero
   hoá từng modality trước fusion (giữ nguyên số slot), buộc mô hình không
   phụ thuộc một modality duy nhất.
3. **β thích ứng theo độ phổ biến** (`--adaptive-beta`):
   `β_i = β_min + (β_max−β_min)·σ((log1p(deg_i) − median)/τ)`,
   `final_i = normalize(β_i·id_i + (1−β_i)·content_i)`.
   So trực tiếp với **rẽ nhánh cứng** của bản gốc (warm dùng β=id_weight, cold
   dùng content thuần).
4. **Đồ thị kNN nội dung + lan truyền** (`--knn-graph --knn-k 5 --knn-alpha 0.1`):
   ghép modality, tìm k láng giềng cosine, bỏ cạnh trùng lặp hoàn toàn
   (cos > 0.99999), cộng vào đồ thị user-item rồi chuẩn hoá đối xứng.
5. **InfoNCE đối xứng + âm cứng** (`--hard-negatives k`): giữ hai chiều
   G→M/M→G, nhấn mạnh k âm cứng nhất trong batch; quét λ rộng hơn.
6. **Đặc trưng cấu trúc** (`--structural`, chỉ Bangkok): giá (log), vị trí
   lat/lng, loại phòng, property type, tiện nghi (top 64), rating và các điểm
   con, cờ superhost/instant book, quy mô host — 108 chiều, chuẩn hoá robust.

Ngoài ra, bước nạp feature có **làm sạch**: zero các chiều gần như không đổi
(std < 1e-6) và báo cáo tỉ lệ hàng trùng lặp; không xoá item để tránh mất
tương tác hợp lệ.

## D.4. Quét λ InfoNCE (chọn trên validation)

Bảng dưới là **1 seed (42)**, cùng ngân sách epoch; cột `Val NDCG@10` dùng để
chọn λ, các cột test chỉ để tham khảo — **không dùng test để chọn**.

### Bangkok (150 epoch)

| λ | Val NDCG@10 | HR@10 | NDCG@10 | Cold HR@10 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0137 | 0.0220 | 0.0118 | 0.0013 |
| 0.01 | 0.0324 | 0.0569 | 0.0298 | 0.0091 |
| **0.05** | **0.0384** | **0.0678** | **0.0374** | 0.0273 |
| 0.1 | 0.0365 | 0.0614 | 0.0351 | 0.0365 |
| 0.2 | 0.0343 | 0.0564 | 0.0330 | **0.0443** |
| 0.5 | 0.0202 | 0.0374 | 0.0208 | 0.0143 |
| 1.0 | 0.0200 | 0.0372 | 0.0207 | 0.0143 |

Chọn **λ = 0.05** theo validation. Đáng chú ý: cold HR@10 đạt đỉnh ở λ = 0.2
(0.0443) dù val NDCG thấp hơn — tức có **đánh đổi All vs Cold**; báo cáo giữ
λ = 0.05 để không tinh chỉnh theo cold test.

### Amazon Video Games (50 epoch)

| λ | Val NDCG@10 | HR@10 | NDCG@10 | Cold HR@10 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0323 | 0.0431 | 0.0211 | 0.0000 |
| **0.01** | **0.0394** | **0.0516** | **0.0255** | 0.0006 |
| 0.05 | 0.0368 | 0.0469 | 0.0236 | 0.0030 |
| 0.1 | 0.0378 | 0.0502 | 0.0252 | 0.0024 |
| 0.2 | 0.0356 | 0.0495 | 0.0248 | 0.0000 |
| 0.5 | 0.0177 | 0.0273 | 0.0137 | 0.0006 |
| 1.0 | 0.0059 | 0.0078 | 0.0040 | 0.0024 |

Chọn **λ = 0.01**. λ ≥ 0.5 sụp đổ (InfoNCE lấn át BPR).

### TikTok toy sample (120 epoch, 82 user)

| λ | Val NDCG@10 | HR@10 | NDCG@10 | Cold HR@10 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0162 | 0.0244 | 0.0183 | 0.0000 |
| **0.01** | **0.0393** | 0.0000 | 0.0000 | 0.0000 |
| 0.05 | 0.0176 | 0.0000 | 0.0000 | 0.0000 |
| 0.1 | 0.0226 | 0.0000 | 0.0000 | 0.0000 |
| 0.2 | 0.0264 | 0.0000 | 0.0000 | 0.0000 |
| 0.5 | 0.0266 | 0.0000 | 0.0000 | 0.0000 |
| 1.0 | 0.0263 | 0.0000 | 0.0000 | 0.0000 |

Chọn **λ = 0.01** theo validation, nhưng test HR@10 = 0 trong khi λ = 0 có 2
hit (0.0244). Với 82 user, **1 hit = 0.0122 HR**, nên đây là nhiễu mẫu nhỏ;
TikTok chỉ dùng để định hướng, không dùng để kết luận.

## D.5. So sánh 5 seed (mean ± std)

<!-- MAIN_TABLE -->

## D.6. Ablation từng hướng

<!-- ABLATION_TABLE -->

## D.7. Chi phí (params, thời gian train/epoch, suy luận)

<!-- COST_TABLE -->

## D.8. Hạn chế & những việc chưa làm (trung thực)

- **Chưa tái lập** LATTICE, FREEDOM, MMGCN, LGMRec, CLCRec, ALDI. Lý do:
  (i) thời gian/GPU 4 GB không đủ để chạy đúng protocol của từng bài;
  (ii) official code giả định format dữ liệu và split khác, tái triển khai
  vội sẽ tạo baseline yếu hơn thực tế — làm sai lệch kết luận. Vì vậy các
  bài này chỉ được **trích dẫn nguồn**, không được dùng để kết luận "vượt".
- **MicroLens chỉ 3 seed** (không phải 5) do mỗi run ~13–15 phút; báo cáo ghi
  rõ n và không gộp MicroLens vào kết luận "≥2 bộ đạt 5 seed".
- **TikTok là toy sample 82 user**; 1 hit ≈ 1.2 HR@10, khoảng tin cậy rất rộng.
  Kết quả TikTok chỉ định hướng, không đủ để kết luận thống kê mạnh.
- **Không có đặc trưng cấu trúc** cho Amazon/MicroLens/TikTok (dữ liệu không
  có metadata tương ứng), nên hướng này chỉ kiểm chứng trên Bangkok.
- **Không có audio MicroLens** trong archive chính thức; đã dùng 3/4 modality.
- Các con số "vượt baseline" chỉ có nghĩa nếu bảng D.5/D.6 cho thấy p<0.05 ở
  **cả All và Cold** trên **≥2 bộ**. Nếu không đạt, không tuyên bố vượt.

## D.9. Tái lập

```powershell
# 1) Quét lambda (chọn theo validation)
.venv\Scripts\python.exe src\experiments\partd_driver.py --stage sweep

# 2) Chọn lambda tốt nhất + chạy 5 seed cho toàn bộ baseline/ablation
.venv\Scripts\python.exe src\experiments\partd_driver.py --stage select
.venv\Scripts\python.exe src\experiments\partd_driver.py --stage main

# 3) MicroLens 3 seed (tuỳ chọn, tốn GPU)
.venv\Scripts\python.exe src\experiments\partd_driver.py --stage micro

# 4) Tổng hợp mean ± std + Welch t-test
.venv\Scripts\python.exe src\experiments\collect_partd.py
```

Artifact: `results/partd/summary_partd.md`, `summary_partd.csv`,
`tests_partd.csv`, `sweep_lambda.md`, `runs_partd.csv`.
