# Kế hoạch kỹ thuật Tuần 7 — Kết hợp Knowledge Distillation & Post-Training Quantization

## 1. Mục tiêu & Câu hỏi nghiên cứu

Kiểm chứng thực nghiệm sự kết hợp giữa **Knowledge Distillation** (Tuần 6) và **Post-Training Quantization** (Tuần 4–5) trên cùng kiến trúc `Mini-Qwen3 (~80M)` và cùng ngân sách huấn luyện (`4,600` bước = `301,465,600` tokens, `seed = 42`):

1. **Chất lượng tuyệt đối (`delta_vs_base_bf16`):** Liệu `Distilled + 4-bit` (`GPTQ W4`, `AWQ W4`, `BnB NF4`) có vượt `Base + 4-bit`, và có thể vượt cả mốc chưa nén `Base BF16` (`4.4318`) trong khi giảm mạnh kích thước/VRAM hay không?
2. **Tương tác Distillation × Quantization (`delta_ppl` nội nhóm):** Mô hình đã chưng cất nhạy cảm hơn hay bền vững hơn trước sai số lượng tử hóa 8-bit/4-bit so với mô hình train bằng nhãn cứng?
3. **Hiệu năng & Tổng tỷ lệ nén so với Teacher chuyên miền (`Qwen3-0.6B-FT`):** Đánh giá toàn diện Perplexity, `Loaded/Avg/Peak VRAM`, `Decode B=1 / B=8` và `Prefill` của đủ **12 cấu hình** trên cùng một phiên GPU `NVIDIA L4`.

## 2. Ma trận thực nghiệm `2 × 5 + 2 Teacher = 12` mô hình

- **Phase 7A — PTQ trên `student-distilled-v1` (`b0c78ca9...`):**
  - Tái sử dụng `scripts/quantize_week04.py --config configs/week07_quant.json --method all --push-hf`.
  - Calibration giữ nguyên **đúng 256 mẫu đầu** trong `calib_indices.json` (`train.bin`, `seq_len=512`, `seed=42`, cô lập hoàn toàn khỏi `val.bin`).
  - Xuất & đẩy 2 mô hình nén tĩnh lên Hugging Face Hub (Public): `student-distilled-gptq-w4` và `student-distilled-awq-w4`, kèm log `outputs/week07/quant/week07_quant_overview.json`.
- **Phase 7B — Unified Benchmark 12 mô hình trên cùng 1 phiên L4:**
  - Tái sử dụng `scripts/benchmark_models.py --config configs/week07_benchmark.json --quant-overview outputs/week07/quant/week07_quant_overview.json`.
  - Nhóm 1 (`base-student`, 5 mô hình): `base-bf16`, `base-bnb-int8`, `base-bnb-nf4`, `base-gptq-w4`, `base-awq-w4`.
  - Nhóm 2 (`distilled-student`, 5 mô hình): `distilled-bf16`, `distilled-bnb-int8`, `distilled-bnb-nf4`, `distilled-gptq-w4`, `distilled-awq-w4`.
  - Nhóm 3 (`teacher-0.6b-ft`, 2 mô hình tham chiếu): `teacher-ft-bf16`, `teacher-ft-nf4` (`e6fdcef7...`).
  - Tính đồng thời `delta_ppl` (nội nhóm so với BF16 của nhóm) và `delta_vs_base_bf16` (toàn cục so với `base-bf16`).

## 3. Sản phẩm & Tiêu chí nghiệm thu

- Cấu hình & mã nguồn: `configs/week07_quant.json`, `configs/week07_benchmark.json`, cập nhật tương thích ngược cho `scripts/quantize_week04.py`, `scripts/benchmark_models.py`, `src/llm_compression_lab/benchmark.py` (`render_week07_combined_charts`), `notebooks/week07_colab_combined.ipynb`, `tests/test_week07_combined.py`.
- Kết quả thực nghiệm Colab L4 (`outputs/week07/`): `quant/week07_quant_overview.json`, `benchmark_raw.json`, `benchmark_summary.csv`, và 3 biểu đồ `chart_week07_ppl_matrix.png`, `chart_week07_pareto.png`, `chart_week07_speed_and_teacher.png`.
- Báo cáo khách quan dựa hoàn toàn trên số đo: `reports/week07_report.md`.
