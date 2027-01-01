# Hướng dẫn Tái lập Thí nghiệm (Reproducibility Guide)

Tài liệu tổng hợp đầy đủ phiên bản môi trường, dữ liệu, danh mục checkpoint đóng băng (`commit SHA`) và lệnh tái lập từ Tuần 1 đến Tuần 8 của dự án **LLM Compression Lab**.

---

## 1. Phần cứng & Phiên bản Môi trường đã kiểm chứng

Dự án vận hành theo mô hình **Hybrid** giữa máy trạm cục bộ (phát triển, kiểm thử, vẽ biểu đồ, biên dịch báo cáo) và Google Colab Pro (huấn luyện, lượng tử hóa, chưng cất và benchmark):

| Thành phần | Môi trường Local (Windows) | Môi trường Colab Pro (Linux + CUDA) |
| :--- | :--- | :--- |
| **Hệ điều hành** | Windows 11 | Linux (`6.6.159+-x86_64`) |
| **GPU** | `NVIDIA GeForce RTX 4060 Laptop` (8 GB) | `NVIDIA L4` (`22.03 GB` VRAM, CUDA `13.0`) |
| **Python** | `3.11.18` (Conda `llm-compression-lab`) | `3.13.18` |
| **PyTorch** | `2.9.1+cu126` | `2.14.1+cu130` |
| **Transformers** | `5.23.0` | `5.24.1` |
| **Safetensors** | `0.8.0` | `0.8.0` |
| **Datasets** | `5.2.0` | `5.0.1` |
| **Quantization** | *(không chạy PTQ Linux-only trên Windows)* | `bitsandbytes==0.51.0`, `llmcompressor==0.16.0`, `compressed-tensors==0.21.0`, `accelerate==1.16.0` |
| **LaTeX** | MiKTeX `24.1` (`xelatex`, `Times New Roman`, `Consolas`) | — |

---

## 2. Danh mục 7 Checkpoint Đóng băng Công khai trên Hugging Face Hub

Mọi phép đo ở Tuần 4, 5, 6 và 7 đều ghim cứng đúng `revision` (commit SHA) để đảm bảo tái lập theo từng bit trọng số:

| # | Vai trò | Repository (`HF Hub Public`) | Commit SHA (`revision`) | Log bằng chứng |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Base Student BF16 (Tuần 3) | `cacancap/mini-qwen3-80m-student-base-v1` | `4d54f659cc157e45a4334ca87c5fabba8beb0b37` | `outputs/week03/run_summary.json` |
| 2 | Base GPTQ W4 (Tuần 4) | `cacancap/mini-qwen3-80m-student-base-gptq-w4` | `02ff9dc1bf03b7bdfb71d201c40c37a9d6d5aaeb` | `outputs/week04/week04_overview.json` |
| 3 | Base AWQ W4 (Tuần 4) | `cacancap/mini-qwen3-80m-student-base-awq-w4` | `c082093a14bff8479394a235da1fc2099ffc0f82` | `outputs/week04/week04_overview.json` |
| 4 | Teacher FT BF16 (Tuần 6A) | `cacancap/qwen3-0.6b-teacher-tinystories-v1` | `e6fdcef7085d29a7daaeb31d392cc64f6fae6c4a` | `outputs/week06/teacher_finetune_summary.json` |
| 5 | Distilled Student BF16 (Tuần 6C) | `cacancap/mini-qwen3-80m-student-distilled-v1` | `b0c78ca9f8a66f2bb166f963ee35f0da8c5a172b` | `outputs/week06/distill_summary.json` |
| 6 | Distilled GPTQ W4 (Tuần 7A) | `cacancap/mini-qwen3-80m-student-distilled-gptq-w4` | `e3c29fbac59c0dd8e9c8fa2a6e7d3361e21b9745` | `outputs/week07/quant/week07_quant_overview.json` |
| 7 | Distilled AWQ W4 (Tuần 7A) | `cacancap/mini-qwen3-80m-student-distilled-awq-w4` | `66a419d37a0a1e76565b38175035c9d21ef78c5a` | `outputs/week07/quant/week07_quant_overview.json` |

*(Ghi chú: Hai mốc gốc công khai là `openai-community/gpt2 @ 607a30d783dfa663caf39e06633721c8d4cfcd7e` cho Tuần 1 và `Qwen/Qwen3-0.6B-Base` cho Tuần 3, 5, 6A.)*

---

## 3. Cấu trúc Cache Dữ liệu & Checkpoint trên Google Drive

Trong môi trường Colab Pro, dữ liệu đã tokenize và checkpoint tạm (`last.pt` / `best.pt` ghi nguyên tử qua file tạm `.tmp`) được đồng bộ với Google Drive để hỗ trợ `--resume` an toàn xuyên phiên:

```text
/content/drive/MyDrive/llm-compression-lab/
├── data_cache/tinystories_qwen3/
│   ├── train.bin            # 453,271,091 tokens (np.uint32)
│   ├── val.bin              # 4,563,985 tokens (np.uint32)
│   ├── calib_indices.json   # 512 chỉ số cố định từ train.bin (seed=42; PTQ lấy 256 đầu)
│   └── dataset_meta.json
├── week03_backup/           # last.pt, best.pt, best_hf/
├── week06_teacher_backup/   # teacher_last.pt, teacher_best.pt, teacher_finetune_summary.json
└── week06_distill_backup/   # last.pt, best.pt, pilot_tuning.json, distill_history.csv
```

Các biến bí mật cần thiết trên Colab Secrets (không bao giờ commit vào Git): `HF_TOKEN` (quyền write), `GH_TOKEN` (tùy chọn để push log nhẹ về GitHub) và `WANDB_API_KEY` (tùy chọn khi bật `--wandb`).

---

## 4. Quy trình & Lệnh Tái lập theo từng Tuần

### Kiểm thử toàn bộ mã nguồn cục bộ (Local — Windows PowerShell)
```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```
Kỳ vọng: **37/37 tests `OK`** (bao phủ Tuần 2–7: kiến trúc `Mini-Qwen3`, pipeline data/train, calibration & PTQ helpers, benchmark metrics, analytical KD loss & teacher-freeze, và logic tổ hợp 12 mô hình).

### Tuần 1 — Khảo sát Hugging Face & GPT-2 (Local)
- Mở [notebooks/week01_huggingface_basics.ipynb](../notebooks/week01_huggingface_basics.ipynb) với kernel Conda `llm-compression-lab` và chạy `Restart Kernel → Run All`.

### Tuần 2 — Tự cài đặt `Mini-Qwen3` & kiểm tra tương thích Quantization
- **Local:** Chạy [notebooks/week02_qwen3_student.ipynb](../notebooks/week02_qwen3_student.ipynb) (tạo `outputs/week02/forward_check.json`).
- **Colab L4:**
  ```bash
  PYTHONPATH=src python scripts/check_colab_quant_compat.py --run-awq
  ```

### Tuần 3 — Chuẩn bị dữ liệu & Huấn luyện Baseline (`301.47M` tokens)
- **Overfit check (Local RTX 4060):**
  ```powershell
  $env:PYTHONPATH = "src"
  python scripts/train_week03.py --config configs/week03.json --mode overfit-check
  ```
- **Full train (Colab L4 — qua [notebooks/week03_colab_train.ipynb](../notebooks/week03_colab_train.ipynb)):**
  ```bash
  PYTHONPATH=src python scripts/train_week03.py --config configs/week03.json --mode prepare-data --data-dir /content/data_cache/tinystories_qwen3 --drive-cache-dir /content/drive/MyDrive/llm-compression-lab/data_cache/tinystories_qwen3
  PYTHONPATH=src python scripts/train_week03.py --config configs/week03.json --mode eval-teacher --data-dir /content/data_cache/tinystories_qwen3
  PYTHONPATH=src python scripts/train_week03.py --config configs/week03.json --mode train --data-dir /content/data_cache/tinystories_qwen3 --work-dir /content/work/week03 --drive-backup-dir /content/drive/MyDrive/llm-compression-lab/week03_backup --micro-batch-size 8 --grad-accum-steps 16 --resume --compile
  ```

### Tuần 4 — Post-Training Quantization (`Base Student`)
Chạy trên Colab L4 qua [notebooks/week04_colab_quantize.ipynb](../notebooks/week04_colab_quantize.ipynb):
```bash
PYTHONPATH=src python scripts/quantize_week04.py --config configs/week04.json --method all --data-dir /content/data_cache/tinystories_qwen3 --work-dir /content/work/week04 --push-to-hub
```

### Tuần 5 — Benchmark PTQ & Hiệu ứng Quy mô (`80M` vs `0.6B`)
Chạy trên Colab L4 qua [notebooks/week05_colab_benchmark.ipynb](../notebooks/week05_colab_benchmark.ipynb):
```bash
PYTHONPATH=src python scripts/benchmark_models.py --config configs/week05.json --data-dir /content/data_cache/tinystories_qwen3 --output-dir outputs/week05
```

### Tuần 6 — Knowledge Distillation (`6A → 6B → 6C`)
Chạy độc lập 3 pha trên Colab L4 qua [notebooks/week06_colab_distill.ipynb](../notebooks/week06_colab_distill.ipynb) (`seed=100` cho 6A, `seed=42` cho 6B/6C):
```bash
# Phase 6A: Fine-tune nhẹ Teacher (450 bước = 14.75M tokens)
PYTHONPATH=src python scripts/distill_week06.py --config configs/week06.json --mode finetune-teacher --data-dir /content/data_cache/tinystories_qwen3 --work-dir /content/work/week06_teacher --drive-backup-dir /content/drive/MyDrive/llm-compression-lab/week06_teacher_backup --micro-batch-size 4 --grad-accum-steps 16 --resume --push-to-hub

# Phase 6B: Pilot Tuning 4 cấu hình (T, alpha) ở 200 bước
PYTHONPATH=src python scripts/distill_week06.py --config configs/week06.json --mode pilot --data-dir /content/data_cache/tinystories_qwen3 --drive-backup-dir /content/drive/MyDrive/llm-compression-lab/week06_distill_backup --teacher-summary-dir /content/drive/MyDrive/llm-compression-lab/week06_teacher_backup --micro-batch-size 4 --grad-accum-steps 32

# Phase 6C: Full Distillation (4,600 bước = 301.47M tokens, T=1.0, alpha=0.5)
PYTHONPATH=src python scripts/distill_week06.py --config configs/week06.json --mode distill --data-dir /content/data_cache/tinystories_qwen3 --work-dir /content/work/week06_distill --drive-backup-dir /content/drive/MyDrive/llm-compression-lab/week06_distill_backup --teacher-summary-dir /content/drive/MyDrive/llm-compression-lab/week06_teacher_backup --micro-batch-size 4 --grad-accum-steps 32 --resume --compile --push-to-hub --use-pilot-best
```

### Tuần 7 — Tổ hợp Distillation + Quantization (`12` mô hình cùng phiên L4)
Chạy trên Colab L4 qua [notebooks/week07_colab_combined.ipynb](../notebooks/week07_colab_combined.ipynb):
```bash
# Phase 7A: Lượng tử hóa student-distilled-v1 bằng đủ 4 phương pháp
PYTHONPATH=src python scripts/quantize_week04.py --config configs/week07_quant.json --method all --data-dir /content/data_cache/tinystories_qwen3 --work-dir /content/work/week07_quant --push-to-hub

# Phase 7B: Benchmark đồng nhất cả 12 mô hình (5 Base + 5 Distilled + 2 Teacher FT)
PYTHONPATH=src python scripts/benchmark_models.py --config configs/week07_benchmark.json --quant-overview outputs/week07/quant/week07_quant_overview.json --data-dir /content/data_cache/tinystories_qwen3 --output-dir outputs/week07
```

### Tuần 8 — Biên dịch Báo cáo Tổng kết LaTeX (`XeLaTeX`)
Yêu cầu MiKTeX / TeX Live đã cài `xelatex` và font hệ thống `Times New Roman`, `Consolas`:
```powershell
Push-Location reports\latex
xelatex -synctex=1 -interaction=nonstopmode -file-line-error main.tex
xelatex -synctex=1 -interaction=nonstopmode -file-line-error main.tex
Pop-Location
```
Trên VS Code (có extension **LaTeX Workshop**), cấu hình cục bộ `.vscode/settings.json` tự động gọi `xelatex (2 passes)` mỗi khi bạn bấm **`Ctrl+S`** trong bất kỳ file nào thuộc `reports/latex/`.
