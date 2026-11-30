# Kết quả đa dataset (MMGCF, seed 42)

HR@10/NDCG@10 trên toàn bộ test; Cold HR@10 = HR@10 trên các test row
có item degree=0 trong train (item lạnh thật). `cold_rows` là số test row
thuộc nhóm lạnh, không phải số item.

| Dataset | Run | Users | Items | Train | Modalities | HR@10 | NDCG@10 | Cold HR@10 | Cold rows | Best ep | Wall (s) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| amazon_video_games | coldcc | 23,971 | 10,352 | 170,564 | text+image | 0.0395 | 0.0192 | 0.1122 | 1676 | 50 | 1 |
| amazon_video_games | lightgcn | 23,971 | 10,352 | 170,564 | — | 0.0505 | 0.0249 | 0.0000 | 1676 | 50 | 77 |
| amazon_video_games | mmgcf | 23,971 | 10,352 | 170,564 | text+image | 0.0512 | 0.0254 | 0.0006 | 1676 | 50 | 113 |
| microlens | coldcc | 98,126 | 17,005 | 484,553 | text+image+video | 0.0208 | 0.0100 | 0.1141 | 6321 | 50 | 2 |
| microlens | lightgcn | 98,126 | 17,005 | 484,553 | — | 0.0230 | 0.0109 | 0.0000 | 6321 | 50 | 648 |
| microlens | mmgcf | 98,126 | 17,005 | 484,553 | text+image+video | 0.0215 | 0.0104 | 0.0047 | 6321 | 50 | 881 |
| tiktok | coldcc | 82 | 1,481 | 1,703 | video+audio+text | 0.0488 | 0.0212 | 0.0690 | 58 | 100 | 0 |
| tiktok | lightgcn | 82 | 1,481 | 1,703 | — | 0.0122 | 0.0053 | 0.0000 | 58 | 30 | 10 |
| tiktok | mmgcf | 82 | 1,481 | 1,703 | video+audio+text | 0.0000 | 0.0000 | 0.0000 | 58 | 100 | 16 |
| tiktok | mmgcf_audio | 82 | 1,481 | 1,703 | audio | 0.0366 | 0.0282 | 0.0000 | 58 | 90 | 15 |
| tiktok | mmgcf_text | 82 | 1,481 | 1,703 | text | 0.0122 | 0.0061 | 0.0000 | 58 | 60 | 14 |
| tiktok | mmgcf_va | 82 | 1,481 | 1,703 | video+audio | 0.0366 | 0.0236 | 0.0000 | 58 | 80 | 16 |
| tiktok | mmgcf_video | 82 | 1,481 | 1,703 | video | 0.0000 | 0.0000 | 0.0000 | 58 | 30 | 51 |

## So sánh trong từng dataset

**amazon_video_games** (so với `mmgcf`)
- `coldcc`: ΔHR@10=-0.0117, Δcold HR@10=+0.1116
- `lightgcn`: ΔHR@10=-0.0007, Δcold HR@10=-0.0006

**microlens** (so với `mmgcf`)
- `coldcc`: ΔHR@10=-0.0008, Δcold HR@10=+0.1093
- `lightgcn`: ΔHR@10=+0.0015, Δcold HR@10=-0.0047

**tiktok** (so với `mmgcf`)
- `coldcc`: ΔHR@10=+0.0488, Δcold HR@10=+0.0690
- `lightgcn`: ΔHR@10=+0.0122, Δcold HR@10=+0.0000
- `mmgcf_audio`: ΔHR@10=+0.0366, Δcold HR@10=+0.0000
- `mmgcf_text`: ΔHR@10=+0.0122, Δcold HR@10=+0.0000
- `mmgcf_va`: ΔHR@10=+0.0366, Δcold HR@10=+0.0000
- `mmgcf_video`: ΔHR@10=+0.0000, Δcold HR@10=+0.0000

