# Week 04 Report — Post-Training Quantization (PTQ) cho `Mini-Qwen3`

## 1. Objective

Áp dụng Post-Training Quantization (PTQ) lên mô hình baseline Tuần 3 (`Mini-Qwen3 ~80M`, `bfloat16`) bằng 4 cấu hình thuộc 3 nhóm thuật toán (`bitsandbytes` INT8/NF4, **GPTQ** 4-bit và **AWQ** 4-bit), xác minh toàn bộ các bản nén đều nạp và chạy inference ổn định (logits hữu hạn, sinh văn bản mạch lạc) trong khi giữ nguyên bản gốc `student-base-v1` để phục vụ benchmark định lượng ở Tuần 5.

## 2. Base Model & Environment

- **Base Model (đóng băng, giữ nguyên không chỉnh sửa)**:
  - Repo: `cacancap/mini-qwen3-80m-student-base-v1`
  - Revision: `4d54f659cc157e45a4334ca87c5fabba8beb0b37`
  - Tham số: `79,979,648` (`58,343,424` tham số bảng `embed_tokens` weight-tied với `lm_head` + `21,636,224` tham số trên `70` lớp `nn.Linear` trong 10 tầng Transformer).
  - Chất lượng gốc (Tuần 3): `val_loss = 1.4887`, `val_ppl = 4.43`.
- **Môi trường thực nghiệm** (nguồn: [colab_quant_compat.json](../outputs/week02/colab_quant_compat.json)):
  - OS / Python: `Linux-6.6.159+-x86_64`, Python `3.13.18` (Google Colab Pro).
  - GPU: `NVIDIA L4` (`22.03 GB` VRAM khả dụng, CUDA `13.0`).
  - Phiên bản thư viện: `torch==2.14.1+cu130`, `transformers==5.24.1`, `safetensors==0.8.0`, `accelerate==1.16.0`, `bitsandbytes==0.51.0`, `llmcompressor==0.16.0`, `compressed-tensors==0.21.0`, `datasets==5.0.1`.
  - **Kiểm tra tương thích trước khi nén**: `hf_qwen3_roundtrip` (`reload_max_abs_diff = 0.0`), `bitsandbytes_nf4` (`ok`, `logits_finite = True`), `llmcompressor` (`oneshot_available = True`, `gptq_modifier_available = True`, `awq_modifier_available = True`, smoke test AWQ 4-bit thành công).
  - **Lý do dùng `llmcompressor` thay cho `AutoGPTQ`/`AutoAWQ`**: Cả hai thư viện cũ đã ngừng duy trì (archived); `llmcompressor` (dự án vLLM) là thư viện kế nhiệm chính thức hỗ trợ gốc kiến trúc `Qwen3ForCausalLM` (có `GQA` và `QK-Norm`) cho đúng hai thuật toán **GPTQ** (`GPTQModifier`) và **AWQ** (`AWQModifier`).

## 3. Calibration Data & Scope of Quantization

- **Dữ liệu Calibration** (chỉ dùng cho `gptq-w4` và `awq-w4`):
  - Nguồn: `256` cửa sổ độ dài `seq_len = 512` (`131,072` tokens) trích cố định từ **`train.bin`** thông qua `calib_indices.json` (`seed = 42`; ví dụ các chỉ số đầu: `4697, 5763, 6514, 8776, ...`).
  - **Kỷ luật tách dữ liệu**: Đã kiểm tra bắt buộc `source_split == "train"` trong code (`load_calibration_samples`); tuyệt đối không dùng `val.bin`.
- **Phạm vi lượng tử hóa**:
  - **Được lượng tử hóa (`70/70` lớp)**: Toàn bộ `70` lớp `nn.Linear` trong 10 tầng Transformer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` — mọi chiều đều chia hết cho `128`, khớp `group_size = 128`).
  - **Giữ nguyên 16-bit (`bfloat16`)**: `embed_tokens` (weight-tied với `lm_head`, `58.34M` tham số) và các lớp `RMSNorm` (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`).

## 4. Quantization Summary

Nguồn bằng chứng: [week04_overview.json](../outputs/week04/week04_overview.json), [bnb-int8_summary.json](../outputs/week04/bnb-int8_summary.json), [bnb-nf4_summary.json](../outputs/week04/bnb-nf4_summary.json), [gptq-w4_summary.json](../outputs/week04/gptq-w4_summary.json), [awq-w4_summary.json](../outputs/week04/awq-w4_summary.json).

| Biến thể | Thuật toán / Công cụ | Số bit | Calibration | `safetensors` (MB) | `in_memory_param` (MB) | Peak VRAM (MB) | Lớp nén | Thời gian | HF Repo & Revision |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `base-bf16` *(mốc gốc)* | Baseline Tuần 3 (`bfloat16`) | 16-bit | Không | ~152.55 | ~152.55 | Đo ở Tuần 5 | 0/70 | — | `cacancap/mini-qwen3-80m-student-base-v1@4d54f659` |
| `bnb-int8` | `bitsandbytes` LLM.int8() | 8-bit | Không | On-the-fly | 243.22* | 272.26 | 70/70 | 16.28s | On-the-fly từ base |
| `bnb-nf4` | `bitsandbytes` NF4 double-quant | 4-bit | Không | On-the-fly | 232.91* | **262.86** | 70/70 | **5.35s** | On-the-fly từ base |
| **`gptq-w4`** | `llmcompressor` GPTQ W4A16 (`g128`) | 4-bit | 256 mẫu `train` | **121.96** | **121.93** | 297.58 | 70/70 | 28.49s | `cacancap/mini-qwen3-80m-student-base-gptq-w4@02ff9dc1` |
| **`awq-w4`** | `llmcompressor` AWQ W4A16_ASYM (`g128`) | 4-bit | 256 mẫu `train` | **122.05** | **122.02** | 297.85 | 70/70 | 124.42s | `cacancap/mini-qwen3-80m-student-base-awq-w4@c082093a` |

*\*Lưu ý về `in_memory_param` của `bnb-int8` và `bnb-nf4`*: Trong lần chạy Tuần 4, hàm tải `bitsandbytes` chưa truyền tường minh `dtype=torch.bfloat16`, nên các lớp giữ nguyên độ chính xác (`embed_tokens` 58.34M tham số) được nạp mặc định ở `float32` (`222.56 MB`) cộng với phần nén `20.64 MB` (`bnb-int8`) hoặc `10.32 MB` (`bnb-nf4`). Sang **Tuần 5 (Benchmark)** sẽ truyền thống nhất `dtype=torch.bfloat16` cho cả 5 mô hình để so sánh VRAM hoàn toàn công bằng.

## 5. Qualitative Sanity Check (5 Prompts)

Cả 4 biến thể đều vượt qua kiểm tra `logits_finite = True` và sinh văn bản trôi chảy trên cùng 5 prompt cố định của Tuần 3 ([bnb-int8_samples.json](../outputs/week04/bnb-int8_samples.json), [bnb-nf4_samples.json](../outputs/week04/bnb-nf4_samples.json), [gptq-w4_samples.json](../outputs/week04/gptq-w4_samples.json), [awq-w4_samples.json](../outputs/week04/awq-w4_samples.json)):

- **`bnb-int8` (8-bit)**: 4/5 mẫu (#1, #2, #4, #5) trùng khớp **100% từng ký tự** với bản gốc `base-bf16` của Tuần 3; mẫu #3 vẫn bám đúng mạch truyện đi mượn thước đo → nén 8-bit bảo toàn gần như nguyên vẹn hành vi model.
- **`bnb-nf4` (4-bit)**: Viết tự nhiên, hội thoại rõ (mẫu #5 kết thúc trọn vẹn truyện ở token thứ 75); có 1 nhầm lẫn chủ thể nhẹ ở mẫu #2 (*"He fell into the ball and got wet. His owner came..."*).
- **`gptq-w4` (4-bit)**: Giữ mạch truyện và ngữ cảnh sát bản gốc nhất trong nhóm 4-bit (mẫu #1 Lily nhặt hoa mang về tặng mẹ cắm bình rất mạch lạc; mẫu #4 có ký tự mã hóa `â€œ` xuất phát từ dữ liệu gốc `TinyStories`).
- **`awq-w4` (4-bit)**: Văn phong mượt (mẫu #3 tự kết thúc trọn vẹn ở 68 token, mẫu #5 có thông điệp rõ ràng), nhưng phân phối xác suất rẽ nhánh nhiều hơn so với bản gốc và xuất hiện 1 câu hơi lạ nghĩa ở mẫu #1 (*"It's not yours to keep. It's my home."* khi nói về chiếc lá).

## 6. Key Observations & Next Steps (Week 5)

1. **Hiệu quả nén thân Transformer vs tổng checkpoint**:
   - Riêng `70` lớp Linear thân Transformer (`21.64M` tham số) giảm từ `41.27 MB` (`bf16`) xuống **`~10.65 MB`** (`gptq-w4`/`awq-w4`) — **tỉ lệ nén ~3.88× (~74.2%)**.
   - Tổng file `model.safetensors` giảm từ `~152.55 MB` xuống **`121.96 MB` (`-20.1%`)** và xác nhận `tie_word_embeddings = True` được bảo toàn nguyên vẹn (không bị nhân đôi `embed_tokens` thành `~233 MB`). Nguyên nhân tổng dung lượng chỉ giảm ~20% là do bảng từ vựng `Qwen3` rất lớn (`151,936` từ → `embed_tokens` 16-bit đã chiếm `111.28 MB`).
2. **Chi phí calibration**: `AWQ` (`124.42s`) lâu gấp ~4.4× so với `GPTQ` (`28.49s`) trên cùng `256` mẫu do phải tìm kiếm lưới hệ số scale bảo vệ kênh trọng số theo activation.
3. **Bước tiếp theo (Tuần 5 — Benchmark)**: Xây dựng pipeline benchmark chuẩn hóa trên cùng **NVIDIA L4** (dùng chung lại cho Tuần 7) để đo định lượng **Perplexity trên `val.bin`**, **tốc độ sinh (`tokens/s`, `ms/token` có warm-up + `torch.cuda.synchronize()`)**, và **dung lượng đĩa vs Peak VRAM** cho cả 5 biến thể (`base-bf16`, `bnb-int8`, `bnb-nf4`, `gptq-w4`, `awq-w4`).
