# Kế hoạch kỹ thuật Tuần 6 — Knowledge Distillation cơ bản (Hinton et al.)

## 1. Mục tiêu

- Triển khai bài toán **Soft-label Knowledge Distillation** theo Hinton et al. (2015) trong PyTorch bằng hàm mất mát kết hợp **KL-Divergence** (soft targets từ Teacher) và **Cross-Entropy** (hard targets từ nhãn thật).
- Bảo toàn tuyệt đối tính đối chứng khoa học cho Tuần 7:
  - Dùng chung tokenizer & vocabulary (`Qwen/Qwen3-0.6B-Base`, `vocab_size = 151,936`).
  - Kiến trúc Student giữ nguyên 100% từ `configs/week02.json` (`Mini-Qwen3 ~80M`).
  - Huấn luyện **Phương án A1**: khởi tạo ngẫu nhiên (`seed = 42`), đúng **`4,600` bước (`301,465,600` tokens)** ngang bằng tuyệt đối với baseline Tuần 3 (`student-base-v1`).

## 2. Cơ sở thực nghiệm & 3 giai đoạn triển khai

Ở Tuần 3 & Tuần 5, đo trên cùng `204,800` token của `val.bin`:
- Zero-shot `Qwen/Qwen3-0.6B-Base`: `val_ppl = 6.5290` (yếu hơn Student Tuần 3 `val_ppl = 4.4315` do chưa thích nghi miền `TinyStories`).

Do đó Tuần 6 chia làm 3 giai đoạn tách biệt (có thể chạy độc lập trên các phiên Colab khác nhau):

1. **Phase 6A — Domain-adapt Teacher (`--mode finetune-teacher`)**:
   - Tinh chỉnh nhẹ `Qwen/Qwen3-0.6B-Base` trên `train.bin` (`450` bước × `32,768` tok/bước = `14.75M` tokens, `seed = 100` tách biệt với Student, `fp32` master weights + `autocast(bfloat16)` + `activation_checkpointing` + chunked CE `chunk_tokens = 256`, `save_interval = 150`).
   - Đóng băng và đẩy lên Hugging Face Hub (`<user>/qwen3-0.6b-teacher-tinystories-v1`, đã mở Public) kèm `revision` vào `outputs/week06/teacher_finetune_summary.json`.
2. **Phase 6B — Pilot Tuning (`--mode pilot`)**:
   - Thử 4 cặp `(T=1.0, α=0.5)`, `(T=1.5, α=0.5)`, `(T=2.0, α=0.5)`, `(T=2.0, α=0.7)` trong `200` bước/cấu hình (`pilot_warmup_steps = 30`, hỗ trợ tự động đọc & gộp kết quả đã lưu trên Drive để không ghi đè mất dữ liệu cũ, hỗ trợ `--compile` và `--wandb`).
   - Ghi bảng xếp hạng `outputs/week06/pilot_tuning.csv` và chọn cặp `(T*, α*)` có `val_ppl` tốt nhất.
3. **Phase 6C — Full Knowledge Distillation (`--mode distill`)**:
   - Chưng cất `Mini-Qwen3 (~80M)` trong `4,600` bước (`seqs_per_step = 128`, `65,536` tok/bước, `seed = 42`):
     - L4 (mục tiêu chính): `micro_batch_size = 4, grad_accum_steps = 32`.
     - A100 (tương thích tự động): `micro_batch_size = 8, grad_accum_steps = 16`.
   - Sử dụng `autograd.Function` giải tích (`chunk_tokens = 1024`) tính đồng thời loss và `p_S - p_T` bằng `fp32` trước khi ép về `s_logits.dtype` (không recompute khi backward, chỉ softmax 1 lần khi $T=1.0$).
   - Bật `torch.compile` cho cả `student` (`raw_student` tách riêng) lẫn `teacher` đóng băng (luôn gọi `teacher(x, use_cache=False)`, có `try/except` fallback về bản gốc nếu compile lỗi).
   - `save_interval = 250` (~30–35 phút/checkpoint trên L4) lưu atomic `last.pt` & `best.pt` lên Google Drive; khi `--resume`, tự động lọc bỏ mọi dòng `step > resume_step` trong `distill_history.csv`.
   - Cuối phiên tự động đẩy `best_hf` lên Hugging Face Hub (`<user>/mini-qwen3-80m-student-distilled-v1`, đã mở Public) và backup toàn bộ log/ảnh (`distill_summary.json`, `distill_history.csv`, `distill_loss_curve.png`, `generation_samples.json`) sang Google Drive.

## 3. Công thức mất mát

$$\mathcal{L}_{\mathrm{KD}} = T^2 \cdot \frac{1}{N}\sum_{i=1}^{N}\mathrm{KL}\!\left(\mathrm{softmax}\!\left(\frac{z_{T,i}}{T}\right)\,\Big\|\,\mathrm{softmax}\!\left(\frac{z_{S,i}}{T}\right)\right)$$

$$\mathcal{L}_{\mathrm{total}} = \alpha \cdot \mathcal{L}_{\mathrm{KD}} + (1 - \alpha) \cdot \mathcal{L}_{\mathrm{CE}}(z_S, y)$$

## 4. Sản phẩm & Tiêu chí nghiệm thu

- `configs/week06.json`, `src/llm_compression_lab/distill.py`, `scripts/distill_week06.py`, `notebooks/week06_colab_distill.ipynb`, `tests/test_week06_distill.py`.
- Unit tests local pass 100% (KL=0 khi logits trùng, `autograd.Function` giải tích khớp tuyệt đối PyTorch chuẩn cả forward & scaled backward trên `fp32`/`bf16`, Teacher đóng băng bit-for-bit & `grad is None`, resume lọc CSV đúng).
- Log thực nghiệm Colab: `outputs/week06/teacher_finetune_summary.json`, `pilot_tuning.csv`, `distill_summary.json`, `distill_history.csv`, `distill_loss_curve.png`, `generation_samples.json` và báo cáo `reports/week06_report.md`.
