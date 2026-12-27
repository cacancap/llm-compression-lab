# Week 03 Report — Huấn luyện và Đánh giá Baseline `Mini-Qwen3`

> **Trạng thái**: Khung báo cáo đã chuẩn bị sẵn; điền số liệu thực tế từ `outputs/week03/` sau khi hoàn tất phiên huấn luyện trên Google Colab Pro.

## 1. Objective

Huấn luyện từ đầu (from scratch) kiến trúc `Mini-Qwen3 (~80M)` chuẩn `Qwen3ForCausalLM` trên bộ dữ liệu nhỏ có giấy phép rõ ràng, kiểm chứng pipeline bằng overfit 1 batch trước khi train đầy đủ, tải lại checkpoint `safetensors` để sinh văn bản, và đối chiếu cơ chế Attention + Backpropagation với mã nguồn.

## 2. Dataset, Tokenizer & Split Hygiene

- **Dataset**: `roneneldan/TinyStories` (giấy phép `CDLA-Sharing-1.0`).
- **Tách dữ liệu**: Sử dụng đúng hai split độc lập `train` và `validation` trước khi ghép chuỗi bằng `eos_token_id` và cắt cửa sổ cố định `seq_len = 512`.
  - Với mỗi cửa sổ `[t_0, t_1, ..., t_512]`: `input = [t_0 .. t_511]`, `target = [t_1 .. t_512]`.
  - Lưu cache nhị phân kiểu `np.uint32` (tránh tràn số vì `vocab_size = 151,936 > 65,535`).
- **Tập Calibration cho Tuần 4 & 7**: Trích cố định `512` cửa sổ (`seed = 42`) từ `train.bin` (`calib_indices.json`), tuyệt đối không dùng `validation`.
- **Tokenizer**: `Qwen/Qwen3-0.6B-Base` (`vocab_size = 151,936`).
- **Thống kê thực tế** *(điền từ `outputs/week03/dataset_meta.json`)*:
  - Train tokens: `TODO`
  - Validation tokens: `TODO`

## 3. Overfit Sanity Check (RTX 4060 Local)

- **Bằng chứng**: [overfit_check.json](../outputs/week03/overfit_check.json)
- **Cấu hình**: `batch_size = 2`, `seq_len = 128`, `150` bước, `bfloat16`, `lr = 1e-3`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU`.
- **Kết quả thực đo**:
  - `initial_loss`: `12.0757` → `step 24`: `2.0227` → `step 49`: `0.0178` → `final_loss (step 149)`: `0.00068`
  - Thời gian chạy: `9.36` giây
  - Peak VRAM: `1,606.34 MB` (~1.57 GB / 8 GB)
  - Gradient norms cuối (`total = 9.65e-4`, `embed_tokens = 8.21e-4`, `layer_first = 1.99e-5`, `layer_last = 7.08e-6`): toàn bộ hữu hạn, hội tụ mượt, xác nhận pipeline forward/loss/backward/optimizer không có lỗi trước khi huấn luyện trên Colab Pro.

## 4. Full Training Configuration & Environment (Colab Pro)

- **Mô hình**: `Mini-Qwen3` (`79,979,648` tham số: `58.34M` embedding + `21.64M` thân Transformer).
- **Siêu tham số**: `seq_len = 512`, `effective_batch = 65,536` tokens/step (`128` chuỗi/step), `max_steps = 4,600` (~301.5M tokens), `AdamW` (`lr = 6e-4 -> 6e-5` cosine warmup `200` bước, `weight_decay = 0.1` chỉ áp lên ma trận Linear thân Transformer, `0.0` cho `embed_tokens` và `RMSNorm`), `grad_clip = 1.0`, `bfloat16`, `torch.compile`.
- **Môi trường & Revision**: *(điền GPU, thời gian train, `hf_repo_id`, `hf_revision` từ `outputs/week03/run_summary.json`)*

## 5. Results & Teacher Reference

| Mô hình | Val Loss | Val Perplexity | Ghi chú / Nguồn |
| --- | ---: | ---: | --- |
| `Mini-Qwen3 (~80M)` — khởi tạo ngẫu nhiên | ~11.93 | ~151,936 | $\ln(V)$ lý thuyết |
| `Mini-Qwen3 (~80M)` — Best Checkpoint (`student-base-v1`) | `TODO` | `TODO` | `outputs/week03/run_summary.json` |
| `Qwen/Qwen3-0.6B-Base` (Zero-shot Teacher Reference) | `TODO` | `TODO` | `outputs/week03/teacher_baseline.json` |

- **Đường cong Train/Validation Loss**: `outputs/week03/loss_curve.png` (dữ liệu thô: `outputs/week03/train_history.csv`).

## 6. Generation Samples & Limitations

*(Trích 5 mẫu từ `outputs/week03/generation_samples.json` sau khi nạp lại bằng `AutoModelForCausalLM.from_pretrained()` và nhận xét các hạn chế: độ lặp, logic cốt truyện, giới hạn domain truyện ngắn.)*

## 7. Attention & Backpropagation Analysis

- **Attention**: Đối chiếu hình `outputs/week03/attention_heatmap.png` (tầng 0 và tầng 9, head 0) — toàn bộ nửa tam giác trên bằng `0.0` (causal mask), các token sau tập trung vào chủ thể/từ khóa đứng trước.
- **Backpropagation & Gradient Flow**:
  - Cross-entropy loss tính trên từng vị trí token độc lập rồi lấy trung bình; `loss.backward()` lan truyền gradient qua mạch tắt **Residual + Pre-Norm (RMSNorm)** và **QK-Norm**.
  - Đối chiếu `grad_norm_embed_tokens`, `grad_norm_layer_first`, `grad_norm_layer_last` trong `outputs/week03/train_history.csv` để xác nhận gradient ổn định, không vanishing/exploding.
