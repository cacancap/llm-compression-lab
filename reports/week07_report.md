# Week 07 Report — Kết hợp Knowledge Distillation và Post-Training Quantization

## 1. Objective

Thực hiện thực nghiệm đối chứng giai thừa (`2 × 5 + 2 Teacher = 12` cấu hình) nhằm đánh giá **khách quan dựa trên số đo** sự kết hợp giữa **Knowledge Distillation** (Tuần 6) và **Post-Training Quantization** (Tuần 4–5), trả lời 3 câu hỏi nghiên cứu:

1. **Chất lượng tuyệt đối (`delta_vs_base_bf16`):** Khi lượng tử hóa cùng một thuật toán 8-bit / 4-bit, `Distilled + Quantized` có giữ được lợi thế perplexity so với `Base + Quantized` không, và `Distilled + 4-bit` có vượt được mốc **`Base BF16` chưa nén (`4.4318`)** hay không?
2. **Tương tác Distillation × Quantization (`delta_ppl` nội nhóm):** Mô hình đã chưng cất tri thức bền vững hơn hay nhạy cảm hơn trước sai số lượng tử hóa so với mô hình train thuần hard-label?
3. **Đánh đổi tổng thể so với Teacher chuyên miền (`Qwen3-0.6B-FT`):** Giữa *chỉ Quantize Teacher (`Teacher FT NF4`)* và *Distill + Quantize Student (`Distilled NF4` / `Distilled GPTQ W4`)*, mỗi phương án thắng ở tiêu chí nào (chất lượng, VRAM thực chạy, dung lượng đĩa, tốc độ sinh)?

---

## 2. Experimental Control & Hardware Protocol

Để tách bạch hoàn toàn tác động của **Distillation** và **Quantization** (không lẫn nhiễu kiến trúc, dữ liệu hay máy chủ GPU):

- **Kiểm soát công bằng 1-đối-1 giữa `Base Student` và `Distilled Student`:**
  - Cùng kiến trúc `Mini-Qwen3` (`79,979,648` tham số duy nhất: `58.34M` embedding 16-bit + `21.64M` trên `70` lớp Linear thân Transformer; `vocab_size = 151,936`).
  - Cùng ngân sách huấn luyện trên `TinyStories`: **`4,600` bước = `301,465,600` tokens** (`seed = 42`, cùng thứ tự batch).
  - Cùng tập calibration cho `GPTQ W4` & `AWQ W4`: **đúng `256` mẫu đầu** trong `calib_indices.json` (`train.bin`, `seq_len = 512`, tách biệt tuyệt đối với `val.bin`).
- **Phần cứng & Môi trường đo đồng nhất (đo cả 12 mô hình trong cùng 1 phiên Colab)** — nguồn: [benchmark_raw.json](../outputs/week07/benchmark_raw.json):
  - GPU: **`NVIDIA L4`** (`22.03 GB` VRAM, CUDA `13.0`), dọn sạch GPU giữa mỗi mô hình (`del model; gc.collect(); empty_cache(); reset_peak_memory_stats()`).
  - Thư viện cố định: `torch==2.14.1+cu130`, `transformers==5.24.1`, `bitsandbytes==0.51.0`, `llmcompressor==0.16.0`, `compressed-tensors==0.21.0`, `safetensors==0.8.0`.
  - Toàn bộ lớp không lượng tử hóa (`embed_tokens`, `lm_head`, `RMSNorm`) của cả 12 mô hình đều nạp thống nhất ở **`torch.bfloat16`**.
  - Perplexity đo ở `float32` trên đúng **`204,800` tokens** (`50 × 8 × 512`) của `val.bin`; Decode greedy `128` token mới (`B=1`, `B=8`), Prefill `8 × 512`, `2` warm-up + `5` lượt đo có `torch.cuda.synchronize()`, kèm `avg_vram_gen_mb` lấy mẫu từng bước sinh token qua `LogitsProcessor`.

---

## 3. Phase 7A — Quantization trên `student-distilled-v1` & Truy vết HF Hub

Nguồn: [outputs/week07/quant/week07_quant_overview.json](../outputs/week07/quant/week07_quant_overview.json). Cả 4 phương pháp đều nén chính xác **`70/70` lớp Linear**, vượt qua kiểm tra `logits_finite = True` và sinh 5 câu chuyện mạch lạc:

| Phương pháp | Thuật toán | Backend | Bits | Calib | File `safetensors` (MB) | Thời gian nén (s) | HF Hub Private Repo & `revision` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `bnb-int8` | `LLM.int8()` | `bitsandbytes` | 8 | `0` | — *(on-the-fly)* | `20.31` | `student-distilled-v1` @ `b0c78ca9...` |
| `bnb-nf4` | `NF4 double quant` | `bitsandbytes` | 4 | `0` | — *(on-the-fly)* | `1.65` | `student-distilled-v1` @ `b0c78ca9...` |
| **`gptq-w4`** | `GPTQ W4A16 (g128)` | `llmcompressor` | 4 | `256` | **`121.96`** | `29.40` | `cacancap/mini-qwen3-80m-student-distilled-gptq-w4` @ **`e3c29fbac59c0dd8e9c8fa2a6e7d3361e21b9745`** |
| **`awq-w4`** | `AWQ W4A16_ASYM (g128)` | `llmcompressor` | 4 | `256` | **`122.05`** | `123.17` | `cacancap/mini-qwen3-80m-student-distilled-awq-w4` @ **`66a419d37a0a1e76565b38175035c9d21ef78c5a`** |

*(Ghi chú: Các mốc `Base` dùng lại đúng commit SHA Tuần 3–4: `student-base-v1 @ 4d54f659...`, `student-base-gptq-w4 @ 02ff9dc1...`, `student-base-awq-w4 @ c082093a...`; mốc Teacher chuyên miền dùng `qwen3-0.6b-teacher-tinystories-v1 @ e6fdcef7...`.)*

---

## 4. Phase 7B — Bảng tổng hợp Benchmark 12 mô hình

Nguồn dữ liệu thô: [outputs/week07/benchmark_summary.csv](../outputs/week07/benchmark_summary.csv) và [outputs/week07/benchmark_raw.json](../outputs/week07/benchmark_raw.json).

### 4.1. Toàn bộ 12 cấu hình đo trên cùng phiên `NVIDIA L4`

| Nhóm | Mô hình | Bits | Val PPL ($\downarrow$) | $\Delta$ PPL *(nội nhóm)* | $\Delta$ vs `Base BF16` | Param GPU (MB) | Linear Body (MB) | Loaded VRAM (MB) | Avg VRAM B=1 (MB) | Decode B=1 (tok/s) | Decode B=8 (tok/s) | Prefill (tok/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base-student` | **Base BF16** | 16 | `4.4318` | `0.0000` | `0.0000` | `152.55` | `41.27` | `152.56` | `162.52` | **`72.42 ± 0.80`** | `550.14` | **`178,705`** |
| `base-student` | Base INT8 | 8 | `4.4337` | `+0.0019` | `+0.0019` | `131.92` | `20.64` | `140.23` | `142.06` | `25.32 ± 0.13` | `180.50` | `65,998` |
| `base-student` | Base NF4 | 4 | `4.4941` | `+0.0623` | `+0.0623` | `121.61` | `10.33` | `130.97` | `132.80` | `51.28 ± 0.59` | `401.78` | `117,163` |
| `base-student` | Base GPTQ W4 | 4 | `4.4832` | `+0.0514` | `+0.0514` | `121.93` | `10.65` | `130.84` | `165.35` | `46.53 ± 0.25` | `361.72` | `135,848` |
| `base-student` | Base AWQ W4 | 4 | `4.5024` | `+0.0706` | `+0.0706` | `122.02` | `10.74` | `130.94` | `165.52` | `46.34 ± 0.10` | `361.05` | `131,155` |
| `distilled-student` | **Distilled BF16** | 16 | **`4.3218`** | `0.0000` | **`-0.1100`** | `152.55` | `41.27` | `162.44` | `164.27` | `71.06 ± 1.07` | **`554.69`** | `173,517` |
| `distilled-student` | **Distilled INT8** | 8 | **`4.3243`** | `+0.0025` | **`-0.1075`** | `131.92` | `20.64` | `140.24` | `142.06` | `24.86 ± 0.35` | `180.59` | `64,571` |
| `distilled-student` | **Distilled NF4** | 4 | **`4.3900`** | `+0.0682` | **`-0.0418`** | **`121.61`** | **`10.33`** | `130.97` | **`132.80`** | **`51.97 ± 0.64`** | **`408.66`** | `118,884` |
| `distilled-student` | **Distilled GPTQ W4** | 4 | **`4.3735`** | `+0.0517` | **`-0.0583`** | `121.93` | `10.65` | **`130.84`** | `165.35` | `47.85 ± 0.36` | `360.08` | `138,617` |
| `distilled-student` | **Distilled AWQ W4** | 4 | **`4.3971`** | `+0.0753` | **`-0.0347`** | `122.02` | `10.74` | `130.94` | `165.52` | `46.54 ± 0.30` | `354.00` | `133,474` |
| `teacher-0.6b-ft` | **Teacher FT (BF16)** | 16 | **`3.8951`** | `0.0000` | `-0.5367` | `1,136.88` | `840.13` | `1,146.89` | `1,157.29` | `26.57 ± 0.13` | `206.18` | `21,794` |
| `teacher-0.6b-ft` | **Teacher FT (NF4)** | 4 | **`4.2050`** | `+0.3099` | `-0.2268` | `506.88` | `210.13` | `522.10` | `532.50` | `18.61 ± 0.19` | `141.07` | `20,949` |

### 4.2. Bảng phân tích tương tác Distillation × Quantization

| Phương pháp | `Base` PPL | `Distilled` PPL | **KD Gain (`Dist − Base`)** | `Base` $\Delta_{\text{quant}}$ | `Distilled` $\Delta_{\text{quant}}$ | Chênh lệch độ nhạy (`Dist − Base`) | `Distilled` vs `Base BF16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16` | `4.4318` | `4.3218` | **`-0.1100`** | `0.0000` | `0.0000` | `0.0000` | **`-0.1100` (-2.48%)** |
| `BnB INT8` | `4.4337` | `4.3243` | **`-0.1094`** | `+0.0019` | `+0.0025` | `+0.0006` | **`-0.1075` (-2.43%)** |
| `GPTQ W4` | `4.4832` | `4.3735` | **`-0.1097`** | `+0.0514` | `+0.0517` | `+0.0003` | **`-0.0583` (-1.32%)** |
| `BnB NF4` | `4.4941` | `4.3900` | **`-0.1041`** | `+0.0623` | `+0.0682` | `+0.0059` | **`-0.0418` (-0.94%)** |
| `AWQ W4` | `4.5024` | `4.3971` | **`-0.1053`** | `+0.0706` | `+0.0753` | `+0.0047` | **`-0.0347` (-0.78%)** |

---

## 5. Visual Analysis

- **Ma trận Perplexity & Độ nhạy lượng tử hóa (`Base` vs `Distilled`):** [chart_week07_ppl_matrix.png](../outputs/week07/chart_week07_ppl_matrix.png)
- **Đường biên Pareto (Chất lượng vs Tham số GPU & Chất lượng vs Avg VRAM thực chạy):** [chart_week07_pareto.png](../outputs/week07/chart_week07_pareto.png)
- **Cân bằng tốc độ suy luận (0% KD overhead) & Chuỗi nén đầu-cuối từ Teacher `0.6B` → `Distilled 4-bit`:** [chart_week07_speed_and_teacher.png](../outputs/week07/chart_week07_speed_and_teacher.png)

---

## 6. Phân tích sâu & Kết luận dựa trên số đo

### 6.1. `Distilled + 4-bit` đánh bại toàn diện cả `Base + 4-bit` lẫn `Base BF16` chưa nén
- **Toàn bộ 3 biến thể `Distilled + 4-bit`** đều đạt `val_ppl` thấp hơn mốc `Base BF16` (`4.4318`):
  - **`Distilled + GPTQ W4`** (`4.3735`, **`-0.0583 PPL` / `-1.32%`** so với `Base BF16`) là cấu hình 4-bit tốt nhất về chất lượng và dung lượng lưu trữ tĩnh (`121.96 MB` `safetensors`, nén `2.5×` so với file đĩa `305.11 MB` của Base và **`9.3×`** so với Teacher `1,136.9 MB`).
  - **`Distilled + BnB NF4`** (`4.3900`, **`-0.0418 PPL` / `-0.94%`** so với `Base BF16`) là cấu hình 4-bit tối ưu nhất cho thực chạy khi đạt **Avg VRAM thấp nhất toàn bảng (`132.80 MB`, giảm `-18.3%` so với `Base BF16`)** và **tốc độ Decode B=1 nhanh nhất nhóm nén (`51.97 tok/s`, B=8 đạt `408.66 tok/s`)**.
- Về định tính, các mẫu sinh từ [gptq-w4_samples.json](../outputs/week07/quant/gptq-w4_samples.json) và [bnb-nf4_samples.json](../outputs/week07/quant/bnb-nf4_samples.json) vẫn giữ được văn phong tự nhiên, Prompt #5 chủ động kết câu bằng `<eos>` (`59` token ở `GPTQ W4`, `69` token ở `NF4`), không xuất hiện sụp đổ lặp vô hạn. (Chỉ riêng `awq-w4` có 1 lỗi lặp cụm nhẹ và 1 ký tự ngoặc kép UTF-8 lẻ ở Prompt #4, nhất quán với việc `AWQ W4` có `val_ppl = 4.3971` kém hơn một chút so với `GPTQ W4` `4.3735`.)

### 6.2. Tương tác Distillation × Quantization: Cộng tính gần như độc lập, KHÔNG "miễn nhiễm" sai số lượng tử hóa
- **Kết quả đo trung thực bác bỏ giả định ngây thơ rằng Distillation làm giảm sai số lượng tử hóa:** Trên **4/4 thuật toán**, $\Delta\mathrm{PPL}_{\mathrm{quant}}$ của `Distilled` đều **nhỉnh hơn rất nhẹ** so với `Base` (`+0.0003` trên `GPTQ W4`, `+0.0006` trên `INT8`, `+0.0047` trên `AWQ W4`, `+0.0059` trên `BnB NF4`).
- **Giải thích cơ chế:** Khi chưng cất tri thức từ Teacher `596M` vào cùng `21.64M` tham số thân Transformer, mật độ thông tin trên từng trọng số của Student tăng lên → trọng số hơi nhạy hơn một chút trước nhiễu làm tròn 4-bit (nhất là với `NF4` không calibration). Điểm sáng là **`GPTQ W4` (dùng ma trận Hessian bù sai số theo cột)** gần như triệt tiêu hoàn toàn độ nhạy tăng thêm này (`+0.0517` vs `+0.0514`).
- **Tại sao kết hợp vẫn thắng lớn về Pareto?** Vì biên cải thiện từ Distillation (**`-0.1100 PPL`**) lớn gần gấp đôi mức suy giảm của lượng tử hóa 4-bit (**`+0.0517 → +0.0753 PPL`**). Hai kỹ thuật hoạt động **gần như trực giao (orthogonal)**: Distillation dịch chuyển toàn bộ đường biên Pareto xuống dưới `-0.104` đến `-0.110 PPL`, còn Quantization dịch chuyển sang trái cắt giảm bộ nhớ/VRAM.

### 6.3. So sánh khách quan: Khi nào KHÔNG nên chọn `Distilled + Quantized`?
Tuân thủ nguyên tắc không mặc định kết hợp luôn tốt hơn trong mọi ngữ cảnh:
1. **Khi ưu tiên tuyệt đối Perplexity và có dư `~550 MB` VRAM, chấp nhận sinh chậm (`18.6 tok/s`):**
   - Chỉ nén 4-bit trực tiếp lên Teacher (**`Teacher FT NF4`**) đạt **`val_ppl = 4.2050`** — vẫn thấp hơn `Distilled 80M BF16` (`4.3218`) và `Distilled GPTQ W4` (`4.3735`), dù mất tới `+0.3099 PPL` khi nén NF4 (mạnh gấp `4.5×` Student NF4 `+0.0682`) và cần VRAM gấp **`4.0×`** (`532.5` vs `132.8 MB`) cũng như chậm hơn **`2.8×`** (`18.6` vs `52.0 tok/s`).
2. **Khi có sẵn `~165 MB` VRAM và cần tốc độ Decode cao nhất trên mô hình 80M:**
   - **`Distilled BF16`** (`4.3218`, `71.1 tok/s`, `164.3 MB` Avg VRAM) vượt trội cả về tốc độ lẫn chất lượng so với `Distilled GPTQ W4` (`4.3735`, `47.9 tok/s`, `165.4 MB` Avg VRAM do vùng đệm giải nén tạm của `compressed-tensors` trên PyTorch eager).
3. **Khi cần đồng thời tốc độ cao (`52 tok/s`), VRAM thực chạy nhỏ nhất (`132.8 MB`, nhỏ hơn `8.7×` Teacher BF16 và `4.0×` Teacher NF4) và vẫn vượt `Base BF16`:**
   - **`Distilled + BnB NF4`** là điểm tối ưu Pareto thực chạy.
4. **Khi cần file triển khai tĩnh trên đĩa nhỏ nhất (`122 MB`, nén `9.3×` so với Teacher BF16) với chất lượng 4-bit cao nhất (`4.3735`):**
   - **`Distilled + GPTQ W4`** là điểm tối ưu Pareto lưu trữ (và sẽ còn tăng tốc mạnh hơn nếu triển khai qua engine chuyên dụng như vLLM/Marlin thay vì PyTorch eager).
5. **Chi phí huấn luyện (Training Cost) vs Inference Cost:** Distillation đòi hỏi chi phí train gấp ~`5.7×` trên L4 (~`10.5` giờ so với `1.9` giờ của Tuần 3), nhưng mang lại **0% overhead tốc độ suy luận** ở tất cả 5 mức bit (hình [chart_week07_speed_and_teacher.png](../outputs/week07/chart_week07_speed_and_teacher.png) khung trái).

---

## 7. Checklist Tuần 7 & Sẵn sàng sang Tuần 8

- [x] Lượng tử hóa thành công `student-distilled-v1` bằng đủ 4 thuật toán với cùng 256 mẫu calibration `train.bin`, đóng băng commit SHA `distilled-gptq-w4` (`e3c29fba...`) và `distilled-awq-w4` (`66a419d3...`) trên HF Hub Private.
- [x] Benchmark đồng nhất **12 mô hình** trên cùng 1 phiên NVIDIA L4 với đầy đủ log thô (`benchmark_raw.json`, `benchmark_summary.csv`) và 3 biểu đồ trực quan đã kiểm chứng sạch nhãn.
- [x] Rút ra kết luận khách quan dựa hoàn toàn trên số đo (gồm cả các trường hợp `Teacher FT NF4` hoặc `Distilled BF16` phù hợp hơn `Distilled + 4-bit`).
- **Bước tiếp theo (Tuần 8):** Tổng hợp toàn bộ bằng chứng Tuần 1 → Tuần 7 thành Báo cáo tổng kết Project I, nội dung Slide thuyết trình, Hướng dẫn tái lập thí nghiệm, và Đề cương nghiên cứu tiếp theo cho Đồ án chuyên ngành.
