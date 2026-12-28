# Week 05 Report — Benchmark Perplexity, Tốc độ & Dung lượng trước/sau Quantization

## 1. Objective

Đo đạc định lượng và công bằng sự đánh đổi (trade-off) giữa **chất lượng (Perplexity)**, **tốc độ suy luận (Decode B=1, Decode B=8 & Prefill)** và **tài nguyên bộ nhớ (Dung lượng đĩa `safetensors`, Bộ nhớ tham số trên GPU, Peak VRAM)** của **5 biến thể** `Mini-Qwen3 (~80M)` trên cùng một GPU cố định trước và sau Post-Training Quantization.

## 2. Benchmark Protocol & Hardware

- **Phần cứng & Môi trường cố định** (nguồn: [benchmark_raw.json](../outputs/week05/benchmark_raw.json)):
  - GPU: **`NVIDIA L4`** (`22.03 GB` VRAM khả dụng, CUDA `13.0`, Google Colab Pro).
  - Thư viện: `torch==2.14.1+cu130`, `transformers==5.24.1`, `bitsandbytes==0.51.0`, `llmcompressor==0.16.0`, `compressed-tensors==0.21.0`.
  - Dọn sạch hoàn toàn bộ nhớ GPU (`del model; gc.collect(); empty_cache(); reset_peak_memory_stats()`) giữa từng biến thể.
- **Độ chính xác nền thống nhất**: Tất cả các lớp không lượng tử hóa (`embed_tokens`, `lm_head`, `RMSNorm`) của cả 5 mô hình đều được xác nhận nạp đúng ở **`torch.bfloat16`** (khắc phục độ lệch `float32` của `bitsandbytes` ở Tuần 4).
- **Perplexity**: Tính cross-entropy loss ở `float32` trên đúng `50` batch × `8` × `512` = **`204,800` tokens** của `val.bin` (`TinyStories validation`), khớp tuyệt đối với mốc Tuần 3.
- **Tốc độ**:
  - **Decode**: Greedy decoding (`do_sample=False`, `use_cache=True`), sinh đúng **`128` token mới** (`max_new_tokens = min_new_tokens = 128`, kiểm đếm thực tế `actual_new_tokens = 128`), `2` lượt warm-up + `5` lượt bấm giờ có `torch.cuda.synchronize()` ở cả `batch_size = 1` và `batch_size = 8`.
  - **Prefill**: Forward `batch_size = 8`, `seq_len = 512` (`4,096` tokens/lượt), `2` warm-up + `5` lượt đo có `torch.cuda.synchronize()`.

## 3. Summary Table

Nguồn dữ liệu thô: [benchmark_summary.csv](../outputs/week05/benchmark_summary.csv) và [benchmark_raw.json](../outputs/week05/benchmark_raw.json).

| Mô hình | Bits | Embed dtype | Val Loss | Val PPL | Δ PPL | Disk `safetensors` (MB) | Param GPU (MB) | Peak VRAM Gen B=1 (MB) | Decode B=1 (tok/s, mean ± std) | Decode B=1 (ms/tok) | Decode B=8 (tok/s) | Prefill (tok/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base-bf16`** | 16 | `bfloat16` | 1.48881 | **4.4318** | `0.0000` | 305.11* | 152.55 | 162.83 | **72.43 ± 0.90** | **13.81** | **558.74 ± 5.31** | **176,893** |
| **`bnb-int8`** | 8 | `bfloat16` | 1.48924 | **4.4337** | **+0.0019** (+0.04%) | On-the-fly | 131.92 (-13.5%) | 142.37 (-12.6%) | 24.86 ± 0.07 | 40.22 | 180.81 ± 1.85 | 63,114 |
| **`bnb-nf4`** | 4 | `bfloat16` | 1.50276 | 4.4941 | +0.0623 (+1.41%) | On-the-fly | **121.61 (-20.3%)** | **133.11 (-18.3%)** | 51.01 ± 0.97 | 19.61 | 403.35 ± 3.72 | 117,688 |
| **`gptq-w4`** | 4 | `bfloat16` | 1.50035 | **4.4832** | **+0.0514** (+1.16%) | **121.96** | 121.93 (-20.1%) | 165.67 (+1.7%) | 46.35 ± 0.25 | 21.57 | 362.85 ± 1.93 | 133,655 |
| **`awq-w4`** | 4 | `bfloat16` | 1.50462 | 4.5024 | +0.0706 (+1.59%) | 122.05 | 122.02 (-20.0%) | 165.84 (+1.8%) | 46.69 ± 0.39 | 21.42 | 361.40 ± 2.90 | 134,301 |

*\*Lưu ý về `Disk safetensors` của `base-bf16` (`305.11 MB`)*: Checkpoint Tuần 3 trên Hugging Face Hub được lưu từ master weights **`float32`** (`79.98M × 4B = 305.11 MB`), rồi khi benchmark nạp lên GPU ở `bfloat16` (`152.55 MB`). Hai checkpoint tĩnh `gptq-w4` (`121.96 MB`) và `awq-w4` (`122.05 MB`) lưu `embed_tokens` ở `bfloat16` + `70` lớp Linear packed 4-bit nên giảm **60.0% (2.5×)** so với file `fp32` trên đĩa và **20.1%** so với bản `bf16` trong bộ nhớ.

## 4. Visual Comparison

- **So sánh Perplexity**: [chart_perplexity.png](../outputs/week05/chart_perplexity.png)
- **So sánh Tốc độ Decode (`B=1`, `B=8`) & Prefill**: [chart_speed.png](../outputs/week05/chart_speed.png)
- **So sánh Dung lượng / Peak VRAM & Trade-off Chất lượng–Bộ nhớ**: [chart_memory_vs_ppl.png](../outputs/week05/chart_memory_vs_ppl.png)

## 5. Trade-off Analysis

1. **Chất lượng (Perplexity — rất ổn định sau nén)**:
   - `base-bf16` tái lập chính xác `val_ppl = 4.4318` (khớp `4.4315` của Tuần 3).
   - **`bnb-int8` gần như không mất chất lượng**: $\Delta\text{PPL} = +0.0019$ (**+0.04%**), giải thích hoàn toàn vì sao ở Tuần 4 nó sinh giống hệt bản gốc trên 4/5 prompt.
   - **Trong nhóm 4-bit**: **`gptq-w4` tốt nhất** ($\Delta\text{PPL} = +0.0514$, **+1.16%**), kế đến là **`bnb-nf4`** ($\Delta\text{PPL} = +0.0623$, **+1.41%**, không cần calibration), và **`awq-w4`** ($\Delta\text{PPL} = +0.0706$, **+1.59%**). Cả 3 bản 4-bit đều giữ độ tụt Perplexity **dưới 1.6%** — kết quả rất tích cực đối với một mô hình nhỏ 80M.

2. **Dung lượng đĩa vs Bộ nhớ tham số GPU vs Peak VRAM**:
   - Khi đồng nhất `embed_dtype = bfloat16`, bộ nhớ tham số trên GPU giảm chính xác theo lý thuyết: `152.55 MB (16-bit)` → `131.92 MB (8-bit)` → `121.61–122.02 MB (4-bit)`. Riêng phần thân `70` lớp Linear (`21.64M` tham số) được nén **~3.88× (~74%)**, trong khi bảng từ vựng `151,936` từ giữ 16-bit (`111.28 MB`) là sàn cố định của tổng dung lượng.
   - **Peak VRAM khi sinh văn bản (`B=1`)**: **`bnb-nf4` tiết kiệm nhất (`133.11 MB`, giảm 18.3% so với `base-bf16`)**, tiếp theo là **`bnb-int8` (`142.37 MB`, giảm 12.6%)**. Ngược lại, `gptq-w4` (`165.67 MB`) và `awq-w4` (`165.84 MB`) nhỉnh hơn `base-bf16` (`162.83 MB`) khoảng `3 MB` do `compressed-tensors` trên PyTorch eager cần vùng nhớ tạm để giải nén khối 4-bit sang `bf16` khi thực thi forward.
   - **Peak VRAM khi đánh giá Perplexity (`B=8, seq_len=512`)**: Cả 5 mô hình đều ở mức `~6.09–6.12 GB` do thành phần chi phối hoàn toàn lúc này là tensor **logits kích hoạt** `[8, 512, 151936]` (`fp32` ≈ ~2.5 GB + cross-entropy buffer), không phải trọng số model.

3. **Tốc độ (Tại sao bản lượng tử hóa chậm hơn `base-bf16` trên model 80M?)**:
   - **Decode (`B=1` / `B=8`)**: `base-bf16` nhanh nhất (**`72.43` / `558.74` tok/s**). Các bản 4-bit đạt `46–51 tok/s` (`B=1`, chậm hơn ~30–36% so với `bf16`), trong đó **`bnb-nf4` nhanh nhất nhóm nén (`51.01` / `403.35` tok/s)**, cao hơn nhẹ `gptq-w4` (`46.35`) và `awq-w4` (`46.69`). **`bnb-int8` chậm nhất (`24.86` / `180.81` tok/s)** do cơ chế tách cột ngoại lai (*mixed-precision outlier decomposition*) của `LLM.int8()` phát sinh chi phí điều phối lớn trên mỗi lớp Linear nhỏ.
   - **Prefill (`B=8, seq_len=512`)**: `base-bf16` đạt **`176,893 tok/s`**, tiếp đến là `awq-w4` (`134,301`) và `gptq-w4` (`133,655` — nhanh hơn `bnb-nf4` `117,688` ở pha compute-bound nhờ dequantize 1 lần trên batch lớn).
   - **Giải thích kỹ thuật cốt lõi**: Lượng tử hóa chỉ giúp tăng tốc độ sinh khi hệ thống bị **nghẽn băng thông bộ nhớ (memory-bandwidth bound)** — thường xảy ra trên model lớn (≥ 7B tham số, nặng hàng chục GB). Với `Mini-Qwen3 (~80M)` chỉ nặng `153 MB` chạy trên GPU **NVIDIA L4** (`300 GB/s`), thời gian đọc trọng số quá nhỏ, nên **chi phí giải nén 4-bit/8-bit và overhead gọi kernel Python/CUDA** trong `transformers` eager lớn hơn phần băng thông tiết kiệm được. (Khi triển khai bằng engine chuyên dụng như vLLM/Marlin trên model lớn hơn, lợi thế tốc độ của 4-bit mới thể hiện rõ.)

4. **Lựa chọn ứng viên cho Tuần 7 (Kết hợp Distillation + Quantization)**:
   - **`gptq-w4`**: Lựa chọn số 1 cho **chất lượng 4-bit & dung lượng tĩnh trên đĩa** (`ΔPPL = +0.051`, `121.96 MB`).
   - **`bnb-nf4`**: Lựa chọn số 1 cho **Peak VRAM thực chạy thấp nhất (`133.11 MB`) & tốc độ decode tốt nhất nhóm nén (`51.0 tok/s`)** mà không cần calibration.
   - Sang **Tuần 7**, ta có thể lượng tử hóa Student đã distill bằng cả **`gptq-w4`** (tĩnh) và **`bnb-nf4`** (on-the-fly) rồi chạy lại nguyên script `scripts/benchmark_models.py` để so sánh toàn diện!
