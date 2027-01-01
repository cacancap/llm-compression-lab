# Kế hoạch tuần 3 — Huấn luyện và đánh giá Baseline `Mini-Qwen3`

## Mục tiêu và đầu ra

Huấn luyện mô hình `Mini-Qwen3 (~80M)` trên tập dữ liệu `roneneldan/TinyStories` (giấy phép `CDLA-Sharing-1.0`), kiểm chứng overfit 1 batch nhỏ trên RTX 4060 local trước khi huấn luyện ~300M tokens trên Google Colab Pro (A100/L4), tải lại checkpoint chuẩn `safetensors` sinh văn bản, và đối chiếu attention + backpropagation với code.

**Sản phẩm đầu ra:**
- Mã nguồn tái sử dụng: `src/llm_compression_lab/data.py`, `checkpoint.py`, `train.py` và CLI `scripts/train_week03.py`.
- Notebook chạy trên Colab Pro: `notebooks/week03_colab_train.ipynb`.
- Bằng chứng thực nghiệm trong `outputs/week03/`: `overfit_check.json`, `teacher_baseline.json`, `train_history.csv`, `loss_curve.png`, `attention_heatmap.png`, `generation_samples.json`, `run_summary.json`.
- Checkpoint chốt mốc `student-base-v1` trên Hugging Face Hub (Public) kèm `revision`.
- Báo cáo ngắn tại [reports/week03_report.md](../reports/week03_report.md).

## Checklist

- [x] Nâng cấp `MiniQwen3Attention` trong `src/llm_compression_lab/model.py` dùng SDPA (`FlashAttention`) khi train, giữ nhánh eager cho heatmap Attention.
- [x] Cài đặt pipeline dữ liệu `uint32` memmap (`data.py`) + đóng băng `calib_indices.json` (từ `train` cho Tuần 4 & 7) + `DeterministicChunkBatcher` đánh chỉ số theo số chuỗi.
- [x] Cài đặt checkpoint nguyên tử (`last.pt` + `best.pt`) và upload Hugging Face Hub (`checkpoint.py`).
- [x] Cài đặt vòng lặp train (`train.py`, `scripts/train_week03.py`): tách `raw_model` khi `--compile`, tắt `weight_decay` cho `embed_tokens` và `RMSNorm`, hỗ trợ `--wandb`, log `grad_norm` theo từng tầng.
- [x] Tạo cấu hình `configs/week03.json`, notebook `notebooks/week03_colab_train.ipynb` và bộ unit test `tests/test_week03_pipeline.py`.
- [x] Chạy pass toàn bộ unit test Tuần 2 & 3 (15/15 `OK`) và chạy `--mode overfit` trên RTX 4060 local (`loss`: `12.0757 -> 0.00068` trong 9.36s, peak VRAM `1.57 GB`, lưu tại `outputs/week03/overfit_check.json`).
- [x] Chạy `notebooks/week03_colab_train.ipynb` trên Google Colab Pro (NVIDIA L4): tạo cache `uint32` lên Drive (`453.27M` train tokens, `4.56M` val tokens), đo mốc Teacher `Qwen/Qwen3-0.6B-Base` (`val_ppl = 6.53`), huấn luyện `301.47M` tokens (`4,600` bước, `best_val_loss = 1.4887`, `best_val_ppl = 4.43`) và đẩy `cacancap/mini-qwen3-80m-student-base-v1@4d54f659cc157e45a4334ca87c5fabba8beb0b37` lên Hugging Face Hub (đã công khai).
- [x] Chạy riêng `scripts/check_colab_quant_compat.py` trên một phiên **Colab L4 độc lập** *(đã hoàn tất ở đầu Tuần 4, kết quả tại `outputs/week02/colab_quant_compat.json`)*.
- [x] Hoàn thiện số liệu và nhận xét hạn chế trong `reports/week03_report.md`.

## Lệnh chạy nhanh

### 1. Kiểm thử & Overfit trên máy local (VS Code + RTX 4060 — 0 CU)
```powershell
$env:PYTHONPATH="src"; D:\IDEs\Miniconda3\envs\llm-compression-lab\python.exe -m unittest discover -s tests -v
$env:PYTHONPATH="src"; D:\IDEs\Miniconda3\envs\llm-compression-lab\python.exe scripts/train_week03.py --config configs/week03.json --mode overfit
```

### 2. Huấn luyện chính trên Google Colab Pro (A100 / L4)
1. Push nhánh `dev/week3` lên GitHub.
2. Mở [week03_colab_train.ipynb](../notebooks/week03_colab_train.ipynb) trên Google Colab Pro, chọn GPU **A100** (hoặc **L4**), bật **Runtime → Background execution**.
3. Điền `HF_REPO_ID` và các Secrets (`HF_TOKEN`, `GH_TOKEN`, tùy chọn `WANDB_API_KEY`), rồi chạy tuần tự từ Cell 1 → Cell 7.

## Hoàn thành khi

- Có đầy đủ bằng chứng `overfit_check.json`, `teacher_baseline.json`, `train_history.csv`, `loss_curve.png`, `attention_heatmap.png`, `generation_samples.json`, `run_summary.json`.
- Checkpoint `best_hf` nạp lại được bằng `AutoModelForCausalLM.from_pretrained()` và đã đóng băng `revision` trên Hugging Face Hub.
- Giải thích được cross-entropy loss, `backward()`, gradient clipping, tách nhóm `weight_decay` và ý nghĩa của heatmap Attention / `grad_norm` theo từng tầng.
