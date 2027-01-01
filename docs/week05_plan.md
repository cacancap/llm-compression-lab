# Kế hoạch tuần 5 — Benchmark định lượng trước & sau Quantization

## Mục tiêu và đầu ra

Đo định lượng và so sánh công bằng **Perplexity**, **Tốc độ (Decode B=1, B=8 & Prefill)** và **Dung lượng đĩa / Bộ nhớ tham số / Peak VRAM** trên cùng GPU **NVIDIA L4** cho cả 5 biến thể của `Mini-Qwen3 (~80M)`: `base-bf16`, `bnb-int8`, `bnb-nf4`, `gptq-w4`, `awq-w4`.

Pipeline `src/llm_compression_lab/benchmark.py` + `scripts/benchmark_models.py` được thiết kế tổng quát theo file cấu hình JSON để **tái sử dụng trực tiếp ở Tuần 7**.

**Sản phẩm đầu ra:**
- Mã nguồn tái sử dụng: `src/llm_compression_lab/benchmark.py`, CLI `scripts/benchmark_models.py`, cấu hình `configs/week05.json`.
- Notebook chạy trên Google Colab L4: `notebooks/week05_colab_benchmark.ipynb`.
- Bằng chứng thực nghiệm trong `outputs/week05/`: `benchmark_raw.json`, `benchmark_summary.csv`, `chart_perplexity.png`, `chart_speed.png`, `chart_memory_vs_ppl.png`, `chart_scale_effect.png`.
- Báo cáo phân tích đánh đổi tại [reports/week05_report.md](../reports/week05_report.md).

## Checklist

- [x] Chốt cấu hình `configs/week05.json` gắn đúng `repo_id` và `revision` từ Tuần 3 & Tuần 4.
- [x] Cài đặt `src/llm_compression_lab/benchmark.py` (nạp thống nhất `dtype=bfloat16`, đo PPL trên `204,800` val tokens, bấm giờ có warm-up + `torch.cuda.synchronize()` lặp 5 lần, đo `loaded_vram_mb` / `avg_vram_gen_mb` và vẽ 4 biểu đồ trade-off + hiệu ứng quy mô `80M` vs `0.6B`).
- [x] Tạo CLI `scripts/benchmark_models.py` và notebook `notebooks/week05_colab_benchmark.ipynb`.
- [x] Viết unit test local `tests/test_week05_benchmark.py` và chạy pass toàn bộ `tests/`.
- [x] Chạy `notebooks/week05_colab_benchmark.ipynb` trên Google Colab Pro (NVIDIA L4) và push `outputs/week05/` về GitHub (đủ 5 biến thể `Mini-Qwen3 80M` + cặp đối chứng quy mô `Qwen3-0.6B` BF16 vs NF4, có `loaded_vram_mb`, `avg_vram_gen_mb` và 4 biểu đồ PNG).
- [x] Hoàn thiện số liệu, phân rã `Embedding` vs `Linear`, hiệu ứng quy mô và phân tích trade-off vào `reports/week05_report.md`.

## Lệnh kiểm tra nhanh trên máy local
```powershell
$env:PYTHONPATH="src"; D:\IDEs\Miniconda3\envs\llm-compression-lab\python.exe -m unittest discover -s tests -v
```
