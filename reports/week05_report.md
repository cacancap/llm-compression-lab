# Week 05 Report — Benchmark Perplexity, Tốc độ & Dung lượng trước/sau Quantization

> **Trạng thái**: Khung báo cáo đã chuẩn bị sẵn; điền số liệu thực tế từ `outputs/week05/benchmark_summary.csv` và `outputs/week05/benchmark_raw.json` sau khi chạy `notebooks/week05_colab_benchmark.ipynb` trên Google Colab NVIDIA L4.

## 1. Objective

Đo đạc định lượng và công bằng sự đánh đổi giữa **chất lượng (Perplexity)**, **tốc độ suy luận (Decode & Prefill throughput)** và **tài nguyên bộ nhớ (Dung lượng đĩa `safetensors`, Bộ nhớ tham số trên GPU, Peak VRAM)** của 5 biến thể `Mini-Qwen3 (~80M)` trước và sau Post-Training Quantization.

## 2. Benchmark Protocol & Hardware

- **Phần cứng cố định**: `NVIDIA L4` (Google Colab Pro, Linux + CUDA) — toàn bộ 5 mô hình đo trong cùng một phiên, dọn sạch VRAM (`del model; gc.collect(); empty_cache(); reset_peak_memory_stats()`) giữa từng mô hình.
- **Độ chính xác nền thống nhất**: Tất cả các lớp không lượng tử hóa (`embed_tokens`, `lm_head`, `RMSNorm`) đều nạp ở **`torch.bfloat16`** (kể cả `bnb-int8` và `bnb-nf4`) để so sánh bộ nhớ hoàn toàn công bằng.
- **Perplexity**: Đo bằng cross-entropy loss ở `float32` trên đúng `50` batch × `8` × `512` = **`204,800` tokens** của `val.bin` (`TinyStories validation`, trùng khớp tuyệt đối với mốc Tuần 3).
- **Tốc độ**:
  - **Decode**: Greedy decoding (`do_sample=False`, `use_cache=True`), `max_new_tokens = min_new_tokens = 128`, `2` lượt warm-up + `5` lượt đo có `torch.cuda.synchronize()`, báo cáo mean ± std & median trên số token thực tế sinh ra ở cả `batch_size = 1` và `batch_size = 8`.
  - **Prefill**: Forward `batch_size = 8`, `seq_len = 512` (`4,096` tokens/lượt), `2` warm-up + `5` lượt đo có `torch.cuda.synchronize()`.

## 3. Summary Table

*(Điền từ `outputs/week05/benchmark_summary.csv`)*

| Mô hình | Bits | Embed dtype | Val Loss | Val PPL | Δ PPL | Disk `safetensors` (MB) | Param GPU (MB) | Peak VRAM Gen B=1 (MB) | Decode B=1 (tok/s) | Decode B=8 (tok/s) | Prefill (tok/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base-bf16` | 16 | `bfloat16` | `TODO` | `TODO` | `0.000` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |
| `bnb-int8` | 8 | `TODO` | `TODO` | `TODO` | `TODO` | On-the-fly | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |
| `bnb-nf4` | 4 | `bfloat16` | `TODO` | `TODO` | `TODO` | On-the-fly | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |
| `gptq-w4` | 4 | `bfloat16` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |
| `awq-w4` | 4 | `bfloat16` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |

## 4. Visual Comparison

- **Perplexity**: [chart_perplexity.png](../outputs/week05/chart_perplexity.png)
- **Tốc độ Decode & Prefill**: [chart_speed.png](../outputs/week05/chart_speed.png)
- **Dung lượng / VRAM & Đánh đổi Chất lượng–Bộ nhớ**: [chart_memory_vs_ppl.png](../outputs/week05/chart_memory_vs_ppl.png)

## 5. Trade-off Analysis

*(Phân tích sau khi có số liệu thực đo:)*
1. **Chất lượng (Perplexity)**: So sánh độ tăng ΔPPL của `bnb-int8`, `bnb-nf4`, `gptq-w4`, `awq-w4` so với `base-bf16` (`4.43`).
2. **Dung lượng đĩa vs Bộ nhớ GPU vs Peak VRAM**: Phân tích rõ tỉ lệ nén riêng thân Transformer (`70` lớp Linear) so với tổng model chứa `embed_tokens` `151,936` từ, và giải thích chênh lệch giữa `in_memory_param_mb` với `peak_vram_mb`.
3. **Tốc độ (kể cả khi bản lượng tử hóa không nhanh hơn)**: Phân tích chi phí giải nén (dequantization overhead) của `bitsandbytes` / `compressed-tensors` trên PyTorch eager so với lợi ích băng thông VRAM ở mô hình nhỏ 80M trên GPU L4.
4. **Lựa chọn ứng viên PTQ tốt nhất** để mang sang kết hợp với Knowledge Distillation ở **Tuần 7**.
