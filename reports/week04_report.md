# Week 04 Report — Post-Training Quantization (PTQ) cho `Mini-Qwen3`

> **Trạng thái**: Khung báo cáo đã chuẩn bị sẵn; điền số liệu thực tế từ `outputs/week02/colab_quant_compat.json` và `outputs/week04/` sau khi chạy xong `notebooks/week04_colab_quantize.ipynb` trên Google Colab L4.

## 1. Objective

Áp dụng Post-Training Quantization (PTQ) lên mô hình baseline Tuần 3 (`Mini-Qwen3 ~80M`, `bfloat16`) bằng các thuật toán `bitsandbytes` (INT8, NF4), **GPTQ** (4-bit) và **AWQ** (4-bit), xác minh các bản nén nạp & chạy inference bình thường trong khi giữ nguyên bản gốc để phục vụ benchmark định lượng ở Tuần 5.

## 2. Base Model & Environment

- **Base Model (đóng băng, không chỉnh sửa)**:
  - Repo: `cacancap/mini-qwen3-80m-student-base-v1`
  - Revision: `4d54f659cc157e45a4334ca87c5fabba8beb0b37`
  - Tham số: `79,979,648` (`58.34M` embedding + `21.64M` trên `70` lớp `nn.Linear` trong 10 tầng Transformer).
  - Chất lượng gốc (Tuần 3): `val_loss = 1.4887`, `val_ppl = 4.43`.
- **Môi trường thực nghiệm** *(điền từ `outputs/week02/colab_quant_compat.json`)*:
  - GPU: `NVIDIA L4 (24 GB VRAM)` (Google Colab Pro, Linux + CUDA).
  - Phiên bản thư viện: `torch`, `transformers`, `bitsandbytes`, `llmcompressor`, `compressed-tensors` (`TODO`).
  - **Lý do chọn `llmcompressor` thay cho `AutoGPTQ`/`AutoAWQ`**: Cả hai thư viện cũ đã ngừng duy trì (archived); `llmcompressor` là thư viện kế nhiệm chính thức hỗ trợ gốc `Qwen3ForCausalLM` (có `GQA` và `QK-Norm`) cho cả hai thuật toán **GPTQ** (`GPTQModifier`) và **AWQ** (`AWQModifier`).

## 3. Calibration Data & Scope of Quantization

- **Dữ liệu Calibration** (chỉ dùng cho `gptq-w4` và `awq-w4`):
  - Nguồn: `256` cửa sổ `seq_len = 512` (`131,072` tokens) trích cố định từ **`train.bin`** qua `calib_indices.json` (`seed = 42`).
  - **Cam kết tách dữ liệu**: Tuyệt đối không dùng `val.bin` trong quá trình calibration.
- **Phạm vi lượng tử hóa**:
  - **Được lượng tử hóa**: Toàn bộ `70` lớp `nn.Linear` trong 10 tầng Transformer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` — `21.64M` tham số, mọi chiều chia hết cho `128` tương thích `group_size = 128`).
  - **Giữ nguyên 16-bit (`bfloat16`)**: `embed_tokens` (weight-tied với `lm_head`, `58.34M` tham số) và các lớp `RMSNorm` (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`).

## 4. Quantization Summary

*(Điền từ `outputs/week04/week04_overview.json` sau khi chạy xong trên Colab L4)*

| Biến thể | Thuật toán / Công cụ | Số bit | Calibration | `safetensors` (MB) | Peak VRAM (MB) | Logits hữu hạn | HF Repo & Revision |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| `base-bf16` *(mốc gốc)* | Baseline Tuần 3 | 16-bit | Không | ~152.5 | `TODO` | True | `cacancap/mini-qwen3-80m-student-base-v1@4d54f659...` |
| `bnb-int8` | `bitsandbytes` LLM.int8() | 8-bit | Không | On-the-fly | `TODO` | `TODO` | On-the-fly từ base |
| `bnb-nf4` | `bitsandbytes` NF4 double-quant | 4-bit | Không | On-the-fly | `TODO` | `TODO` | On-the-fly từ base |
| `gptq-w4` | `llmcompressor` GPTQ W4A16 (`g128`) | 4-bit | 256 mẫu `train` | `TODO` | `TODO` | `TODO` | `TODO` |
| `awq-w4` | `llmcompressor` AWQ W4A16_ASYM (`g128`) | 4-bit | 256 mẫu `train` | `TODO` | `TODO` | `TODO` | `TODO` |

## 5. Qualitative Sanity Check (5 Prompts)

*(So sánh nhanh đầu ra từ `outputs/week04/<method>_samples.json` với `outputs/week03/generation_samples.json` để kiểm tra xem sau khi nén xuống 8-bit / 4-bit model có bị lặp vô nghĩa hay giữ được mạch truyện.)*

## 6. Key Observations & Next Steps (Week 5)

- Phân tích tỉ lệ nén thực tế của phần thân Transformer (`21.64M` Linear) so với tổng checkpoint (chứa `58.34M` embedding 16-bit).
- Bước tiếp theo (Tuần 5): Đo định lượng **Perplexity trên `val.bin` cố định**, **tốc độ sinh (tokens/s với warm-up + `torch.cuda.synchronize()`)**, và **dung lượng đĩa vs VRAM** của cả 5 mô hình trên cùng GPU NVIDIA L4.
