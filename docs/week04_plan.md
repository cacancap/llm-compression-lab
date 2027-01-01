# Kế hoạch tuần 4 — Post-Training Quantization (PTQ)

## Mục tiêu và đầu ra

Lượng tử hóa mô hình baseline Tuần 3 (**`cacancap/mini-qwen3-80m-student-base-v1`**, revision **`4d54f659cc157e45a4334ca87c5fabba8beb0b37`**) bằng 4 phương pháp PTQ (`bnb-int8`, `bnb-nf4`, `gptq-w4`, `awq-w4`), giữ nguyên bản gốc `bf16`, đảm bảo dữ liệu calibration trích hoàn toàn từ `train.bin`, và lưu các mô hình đã nén để phục vụ **Tuần 5 (Benchmark)**.

**Sản phẩm đầu ra:**
- Mã nguồn tái sử dụng: `src/llm_compression_lab/quantize.py`, CLI `scripts/quantize_week04.py`, cấu hình `configs/week04.json`.
- Notebook chạy trên Google Colab L4: `notebooks/week04_colab_quantize.ipynb`.
- Bằng chứng tương thích môi trường: `outputs/week02/colab_quant_compat.json`.
- Bằng chứng lượng tử hóa: `outputs/week04/<method>_summary.json`, `outputs/week04/<method>_samples.json`, `outputs/week04/week04_overview.json`.
- Checkpoint tĩnh đã nén đẩy lên Hugging Face Hub (Public) kèm `revision` cố định (`student-base-gptq-w4`, `student-base-awq-w4`).
- Báo cáo Tuần 4 tại [reports/week04_report.md](../reports/week04_report.md).

## Checklist

- [x] Chuẩn bị cấu hình `configs/week04.json` cố định mốc `student-base-v1@4d54f659...` và 4 biến thể PTQ.
- [x] Cài đặt `src/llm_compression_lab/quantize.py` (nạp calibration kiểm tra chặt `source_split == "train"`, đo footprint, sanity check logits + sinh 5 mẫu, chạy `bitsandbytes` và `llmcompressor`).
- [x] Tạo CLI `scripts/quantize_week04.py` và notebook `notebooks/week04_colab_quantize.ipynb`.
- [x] Viết unit test local `tests/test_week04_quant_helpers.py` và kiểm chứng pass toàn bộ `tests/`.
- [x] Chạy Giai đoạn 1 trên Google Colab L4: `scripts/check_colab_quant_compat.py --run-awq` → `outputs/week02/colab_quant_compat.json` (`ok` toàn bộ cho `Qwen3ForCausalLM`, `bitsandbytes==0.51.0`, `llmcompressor==0.16.0`).
- [x] Chạy Giai đoạn 2 trên Google Colab L4 (`notebooks/week04_colab_quantize.ipynb`): hoàn tất 4/4 biến thể (`bnb-int8`, `bnb-nf4`, `gptq-w4`, `awq-w4`), nén đúng `70/70` lớp Linear, đẩy `gptq-w4@02ff9dc1` & `awq-w4@c082093a` lên Hugging Face Hub (Public), push `outputs/week04/` về GitHub.
- [x] Điền số liệu thực đo và nhận xét vào `reports/week04_report.md`.

## Lưu ý về công cụ & học phần

- Theo [roadmap_8_weeks.md](roadmap_8_weeks.md), mục tiêu PDF đề cập `bitsandbytes`, **GPTQ** và **AWQ** (`AutoGPTQ`/`AutoAWQ`).
- Do cả `AutoGPTQ` và `AutoAWQ` đều đã ngừng duy trì (archived) và không tương thích tốt với `Qwen3ForCausalLM` trên `PyTorch 2.9` + `Transformers 5.x`, dự án sử dụng **`llmcompressor`** (thư viện kế nhiệm chính thức của dự án vLLM) để thực thi chính xác hai thuật toán **GPTQ (`GPTQModifier`, W4A16)** và **AWQ (`AWQModifier`, W4A16_ASYM)** cùng **`bitsandbytes`** (`LLM.int8()` và `NF4`).

## Lệnh kiểm tra nhanh trên máy local
```powershell
$env:PYTHONPATH="src"; D:\IDEs\Miniconda3\envs\llm-compression-lab\python.exe -m unittest discover -s tests -v
```
