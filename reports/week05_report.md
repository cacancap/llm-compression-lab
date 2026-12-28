# Week 05 Report — Benchmark Perplexity, Tốc độ & Dung lượng/VRAM trước/sau Quantization

## 1. Objective

Đo đạc định lượng và công bằng sự đánh đổi (trade-off) giữa **chất lượng (Perplexity)**, **tốc độ suy luận (Decode B=1, Decode B=8 & Prefill)** và **tài nguyên bộ nhớ (Dung lượng đĩa `safetensors`, Phân rã `Embedding 16-bit` vs `Lớp Linear`, Loaded VRAM, Average VRAM và Peak VRAM)** của **5 biến thể `Mini-Qwen3 (~80M)`** cùng **cặp đối chứng quy mô `Qwen/Qwen3-0.6B-Base` (BF16 vs NF4)** trên cùng một GPU cố định.

## 2. Benchmark Protocol & Hardware

- **Phần cứng & Môi trường cố định** (nguồn: [benchmark_raw.json](../outputs/week05/benchmark_raw.json)):
  - GPU: **`NVIDIA L4`** (`22.03 GB` VRAM khả dụng, CUDA `13.0`, Google Colab Pro).
  - Thư viện: `torch==2.14.1+cu130`, `transformers==5.24.1`, `bitsandbytes==0.51.0`, `llmcompressor==0.16.0`, `compressed-tensors==0.21.0`.
  - Dọn sạch hoàn toàn bộ nhớ GPU (`del model; gc.collect(); empty_cache(); reset_peak_memory_stats()`) giữa từng mô hình.
- **Độ chính xác nền thống nhất**: Toàn bộ các lớp không lượng tử hóa (`embed_tokens`, `lm_head`, `RMSNorm`) của cả 7 cấu hình đều được xác nhận nạp đúng ở **`torch.bfloat16`**.
- **Perplexity**: Cross-entropy loss ở `float32` trên đúng `50` batch × `8` × `512` = **`204,800` tokens** của `val.bin` (`TinyStories validation`).
- **Tốc độ & VRAM trung bình**:
  - **Decode**: Greedy decoding (`do_sample=False`, `use_cache=True`), sinh đúng **`128` token mới**, `2` lượt warm-up + `5` lượt bấm giờ có `torch.cuda.synchronize()` ở cả `batch_size = 1` và `batch_size = 8`.
  - **VRAM trung bình (`avg_vram_gen_mb`)**: Đo trên 1 lượt decode riêng biệt sau 5 lượt bấm giờ (không gây overhead lên tốc độ), lấy mẫu `torch.cuda.memory_allocated()` tại **mỗi bước sinh token `1..128`** qua `LogitsProcessor`.
  - **Prefill**: Forward `batch_size = 8`, `seq_len = 512` (`4,096` tokens/lượt), `2` warm-up + `5` lượt đo có `torch.cuda.synchronize()`.

## 3. Summary Table

Nguồn dữ liệu thô: [benchmark_summary.csv](../outputs/week05/benchmark_summary.csv) và [benchmark_raw.json](../outputs/week05/benchmark_raw.json).

### 3.1. Nhóm chính — `Mini-Qwen3 (~80M)` (`70` lớp Linear thân Transformer)

| Mô hình | Bits | Val PPL | Δ PPL | Emb 16b (MB) | Linear Body (MB) | Param GPU (MB) | Loaded VRAM (MB) | Avg VRAM B=1 (MB) | Peak VRAM B=1 (MB) | Decode B=1 (tok/s) | Decode B=8 (tok/s) | Prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base-bf16`** | 16 | **4.4318** | `0.0000` | 111.28 | 41.27 (1.0×) | 152.55 | 152.56 | 162.52 | 162.83 | **73.96 ± 1.18** | **568.86** | **176,552** |
| **`bnb-int8`** | 8 | **4.4337** | **+0.0019** (+0.04%) | 111.28 | 20.64 (**2.0×**) | 131.92 | 140.23 | 142.06 | 142.37 | 25.25 ± 0.22 | 179.24 | 65,647 |
| **`bnb-nf4`** | 4 | 4.4941 | +0.0623 (+1.41%) | 111.28 | **10.33 (4.0×)** | **121.61** | 130.97 | **132.80** | **133.11** | 51.22 ± 0.87 | 397.37 | 118,773 |
| **`gptq-w4`** | 4 | **4.4832** | **+0.0514** (+1.16%) | 111.28 | 10.65 (**3.9×**) | 121.93 | **130.84** | 165.35 | 165.67 | 48.20 ± 0.52 | 376.55 | 137,900 |
| **`awq-w4`** | 4 | 4.5024 | +0.0706 (+1.59%) | 111.28 | 10.74 (**3.8×**) | 122.02 | 130.94 | 165.52 | 165.84 | 48.22 ± 0.68 | 367.14 | 134,451 |

*(Ghi chú dung lượng đĩa `safetensors`: `base-bf16` trên HF Hub được lưu từ master weights `fp32` nên file đĩa là `305.11 MB`; hai bản nén tĩnh `gptq-w4` `121.96 MB` và `awq-w4` `122.05 MB` giảm **60.0% / 2.5×** so với file `fp32` gốc và **20.1%** so với `bf16` trong bộ nhớ.)*

### 3.2. Nhóm đối chứng quy mô — `Qwen/Qwen3-0.6B-Base` (`196` lớp Linear thân Transformer)

| Mô hình | Bits | Val PPL (zero-shot) | Δ PPL | Emb 16b (MB) | Linear Body (MB) | Param GPU (MB) | Loaded VRAM (MB) | Avg VRAM B=1 (MB) | Peak VRAM B=1 (MB) | Decode B=1 (tok/s) | Prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-0.6B (BF16)`** | 16 | 6.5290 | `0.0000` | 296.75 | 840.13 (1.0×) | 1,136.88 | 1,146.89 | 1,157.29 | 1,166.80 | 26.75 ± 0.34 | 22,149 |
| **`Qwen3-0.6B (NF4)`** | 4 | 7.5441 | +1.0151 (+15.5%) | 296.75 | **210.13 (4.0×)** | **506.88 (-55.4%)** | **522.10 (-54.5%)** | **532.50 (-54.0%)** | **542.13 (-53.5%)** | 18.63 ± 0.17 | 21,141 (-4.5%) |

## 4. Visual Comparison

- **So sánh Perplexity**: [chart_perplexity.png](../outputs/week05/chart_perplexity.png)
- **So sánh Tốc độ Decode (`B=1`, `B=8`) & Prefill**: [chart_speed.png](../outputs/week05/chart_speed.png)
- **Phân rã Embedding vs. 70 lớp Linear, Avg/Peak VRAM & Trade-off**: [chart_memory_vs_ppl.png](../outputs/week05/chart_memory_vs_ppl.png)
- **Hiệu ứng quy mô (`80M` vs `0.6B` — tại sao model càng lớn nén 4-bit càng giảm VRAM mạnh)**: [chart_scale_effect.png](../outputs/week05/chart_scale_effect.png)

## 5. Trade-off Analysis

1. **Chất lượng (Perplexity — giữ cực tốt trên `Mini-Qwen3`)**:
   - `bnb-int8` gần như lossless ($\Delta\text{PPL} = +0.0019$, **+0.04%**).
   - Trong nhóm 4-bit của `Mini-Qwen3`, **`gptq-w4` tốt nhất** ($\Delta\text{PPL} = +0.0514$, **+1.16%**), kế đến là **`bnb-nf4`** (+1.41%) và **`awq-w4`** (+1.59%) — toàn bộ đều mất mát dưới **1.6%**.
   - Ngược lại, khi nén `Qwen3-0.6B-Base` bằng `NF4` (không calibration) trên miền chưa fine-tune `TinyStories`, PPL tăng mạnh hơn (+15.5%, từ `6.53 → 7.54`), nhấn mạnh tầm quan trọng của **calibration (GPTQ/AWQ)** và tính đặc thù theo miền dữ liệu.

2. **Phân rã Bộ nhớ, Loaded vs. Average vs. Peak VRAM & Hiệu ứng Quy mô**:
   - **Trên `Mini-Qwen3 (~80M)`**: Cả 3 thuật toán 4-bit đều nén đúng **3.84× – 4.00×** riêng `70` lớp Linear (`41.27 MB → 10.33–10.74 MB`). Lý do tổng bộ nhớ chỉ giảm **-20.1%** (`152.55 → 121.6–122.0 MB`) là vì bảng từ vựng `151,936` từ giữ 16-bit (`111.28 MB`) chiếm tới **73%** kích thước mô hình.
   - **Sự khác biệt rất rõ giữa `Loaded VRAM` và `Avg VRAM` của `GPTQ/AWQ` vs `BnB NF4`**:
     - Khi vừa load xong (`loaded_vram_mb`), cả `gptq-w4` (`130.84 MB`), `awq-w4` (`130.94 MB`) và `bnb-nf4` (`130.97 MB`) đều giảm đồng đều **-14.2%** so với `base-bf16` (`152.56 MB`).
     - Khi bắt đầu chạy sinh văn bản (`avg_vram_gen_b1_mb`), **`bnb-nf4` chỉ tăng thêm 1.8 MB (`132.80 MB`, giảm -18.3% so với `base-bf16`)**, còn `gptq-w4` và `awq-w4` tăng thêm ~34.5 MB (`165.4–165.5 MB`) do `compressed-tensors` trên PyTorch eager phải cấp phát vùng nhớ đệm giải nén tạm các lớp 4-bit sang `bf16` khi forward.
   - **Chứng minh thực nghiệm hiệu ứng quy mô trên `Qwen3-0.6B` ([chart_scale_effect.png](../outputs/week05/chart_scale_effect.png))**: Khi nâng quy mô lên `0.6B` (thân Linear chiếm **73.9%** tổng model thay vì 27.1%), nén 4-bit `NF4` cắt giảm ngoạn mục **`-55.4%` tổng tham số (`1,137 → 507 MB`)**, **`-54.5%` Loaded VRAM (`1,147 → 522 MB`)** và **`-54.0%` Average VRAM (`1,157 → 532 MB`)**!

3. **Tốc độ (Decode & Prefill — Overhead giải nén vs. Băng thông bộ nhớ)**:
   - Trên `Mini-Qwen3 (~80M)`, `base-bf16` nhanh nhất ở cả Decode (`73.96 / 568.86 tok/s`) và Prefill (`176.6k tok/s`). Trong nhóm nén, **`bnb-nf4` dẫn đầu Decode (`51.22 / 397.37 tok/s`)**, còn `gptq-w4`/`awq-w4` nhanh hơn ở Prefill (`134–138k tok/s`). `bnb-int8` chậm nhất (`25.25 tok/s`) do overhead tách cột ngoại lai của `LLM.int8()`.
   - Khi sang quy mô lớn hơn (`Qwen3-0.6B`), khoảng cách Prefill giữa `BF16` (`22,149 tok/s`) và `NF4` (`21,141 tok/s`) đã thu hẹp xuống chỉ còn **-4.5%** (so với -33% trên `80M`), khẳng định rõ nguyên lý: trên model càng lớn, lợi ích giảm băng thông của 4-bit càng bù đắp tốt hơn cho chi phí giải nén.

4. **Lựa chọn ứng viên cho Tuần 7 (Kết hợp Distillation + Quantization)**:
   - **`gptq-w4`**: Tốt nhất về **chất lượng 4-bit** ($\Delta\text{PPL} = +0.051$) và **dung lượng lưu trữ tĩnh (`121.96 MB`)**.
   - **`bnb-nf4`**: Tốt nhất về **Average & Peak VRAM thực chạy (`132.8 / 133.1 MB`)** và **tốc độ Decode trong nhóm nén (`51.2 tok/s`)** mà không cần calibration.
