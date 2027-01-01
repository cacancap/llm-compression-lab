# Week 06 Report — Knowledge Distillation cơ bản (Hinton et al., `Qwen3-0.6B` → `Mini-Qwen3 ~80M`)

## 1. Objective

Xây dựng, kiểm chứng và đánh giá thực nghiệm pipeline **Soft-Label Knowledge Distillation** (Hinton et al., 2015) bằng PyTorch giữa hai mô hình dùng **chung tokenizer & vocabulary (`Qwen/Qwen3-0.6B-Base`, `vocab_size = 151,936`)**:

- **Teacher:** `Qwen/Qwen3-0.6B-Base` (`~596M` tham số), được thích nghi miền (domain adaptation) nhẹ trên `TinyStories` ở Phase 6A rồi đóng băng hoàn toàn (`eval()`, `requires_grad=False`, `torch.no_grad()`).
- **Student:** `MiniQwen3ForCausalLM` (`79,979,648` tham số duy nhất — `58.34M` embedding + `21.64M` thân Transformer), giữ nguyên 100% kiến trúc [week02.json](../configs/week02.json), `seed = 42` và tổng ngân sách huấn luyện **`301,465,600` tokens (`4,600` bước)** như mốc gốc Tuần 3 (`student-base-v1`) để đảm bảo đối chứng công bằng 1-đối-1 cho Tuần 7.

---

## 2. Cơ sở lý thuyết: Soft-Label & "Dark Knowledge"

Với chuỗi đầu vào $x$ và nhãn thật tiếp theo $y$ tại mỗi vị trí $i \in \{1, \dots, N\}$ ($N = B \times L$), Teacher đóng băng xuất logits $z_{T,i} \in \mathbb{R}^{V}$ và Student xuất logits $z_{S,i} \in \mathbb{R}^{V}$ ($V = 151{,}936$). Với nhiệt độ $T > 0$:

$$p_{T,i}^{(T)} = \mathrm{softmax}\!\left(\frac{z_{T,i}}{T}\right), \qquad \log p_{S,i}^{(T)} = \mathrm{log\_softmax}\!\left(\frac{z_{S,i}}{T}\right)$$

Hàm mất mát **Forward KL-Divergence** (trung bình theo token, nhân hệ số $T^2$ để giữ nguyên thang độ lớn gradient khi thay đổi $T$):

$$\mathcal{L}_{\mathrm{KD}} = T^2 \cdot \frac{1}{N}\sum_{i=1}^{N}\mathrm{KL}\!\left(p_{T,i}^{(T)} \,\Big\|\, p_{S,i}^{(T)}\right)$$

Hàm mất mát tổng hợp phối hợp **soft targets** từ Teacher và **hard targets** từ nhãn thật:

$$\mathcal{L}_{\mathrm{total}} = \alpha \cdot \mathcal{L}_{\mathrm{KD}} + (1 - \alpha) \cdot \mathcal{L}_{\mathrm{CE}}(z_S, y)$$

**Ý nghĩa thông tin của soft-label ("Dark Knowledge"):**
- Nhãn cứng (hard-label CE) chỉ cung cấp 1 bit thông tin đúng/sai tại mỗi vị trí (đúng 1 token nhận xác suất `1.0`, toàn bộ `151,935` token còn lại bị ép về `0.0`).
- Nhãn mềm từ Teacher truyền đạt **cấu trúc tương đồng ngữ nghĩa giữa các từ ứng viên** (ví dụ sau *"Lily picked up a pretty ___"*, Teacher phân bổ xác suất hợp lý cho `flower`, `rose`, `leaf`, `stone` và gần như `0` cho các token vô lý), giúp Student nhỏ học nhanh hơn, ít nhiễu gradient hơn và khái quát hóa tốt hơn.

---

## 3. Experimental Protocol, Hardware & Frozen Revisions

- **Môi trường & Phần cứng cố định** (nguồn: [teacher_finetune_summary.json](../outputs/week06/teacher_finetune_summary.json), [pilot_tuning.json](../outputs/week06/pilot_tuning.json), [distill_summary.json](../outputs/week06/distill_summary.json)):
  - GPU: **`NVIDIA L4`** (`22.03 GiB` VRAM, Google Colab Pro), `bfloat16` mixed precision.
  - Thư viện: `torch==2.14.1+cu130`, `transformers==5.24.1`, `safetensors==0.8.0`.
  - Dữ liệu: `roneneldan/TinyStories` (`CDLA-Sharing-1.0`), cache `np.uint32` `train.bin` (`453.27M` tokens) / `val.bin` (`4.56M` tokens). Toàn bộ phép đo `val_loss` / `val_perplexity` ở 6A, 6B, 6C cố định **`eval_chunks = 400` (`204,800` tokens)** khớp tuyệt đối với Tuần 3 & Tuần 5.
- **Tối ưu kỹ thuật nổi bật trên NVIDIA L4 (`V = 151,936`):**
  - Cài đặt `_ChunkedDistillationLossFn(torch.autograd.Function)` trong [distill.py](../src/llm_compression_lab/distill.py) tính đồng thời loss và gradient giải tích $\frac{1}{N}[\alpha T (p_S^{(T)} - p_T^{(T)}) + (1-\alpha)(p_S^{(1)} - \mathbf{e}_y)]$ hoàn toàn ở `fp32` theo từng lát `chunk_tokens = 1024` rồi ép về `bf16` — loại bỏ hoàn toàn backward recomputation (tăng tốc **~2.0×** trên L4 ngay cả khi chưa compile, và ở $T = 1.0$ chỉ tính `softmax` Student đúng 1 lần).
  - Bật `torch.compile` cho cả Student (`raw_student` tách riêng) lẫn Teacher đóng băng (`use_cache=False`), kết hợp nạp checkpoint resume qua CPU (`map_location="cpu"` + `del ckpt`), giải phóng `logits` sau `.backward()` và lọc sạch `step > resume_step` trong CSV khi `--resume`.
- **Bảng truy vết mô hình đóng băng trên Hugging Face Hub (Public):**

| Vai trò | HF Hub Repository | Commit SHA (`revision`) | Tham số | Val PPL (`204.8k` tok) |
| :--- | :--- | :--- | :---: | :---: |
| **Teacher gốc (Zero-shot)** | `Qwen/Qwen3-0.6B-Base` | `main` | `596M` | `6.5290` |
| **Teacher chuyên miền (Phase 6A)** | `cacancap/qwen3-0.6b-teacher-tinystories-v1` | `e6fdcef7085d29a7daaeb31d392cc64f6fae6c4a` | `596M` | **`3.8942`** |
| **Base Student (Tuần 3)** | `cacancap/mini-qwen3-80m-student-base-v1` | `4d54f659cc157e45a4334ca87c5fabba8beb0b37` | `79.98M` | `4.4315` |
| **Distilled Student (Tuần 6C)** | `cacancap/mini-qwen3-80m-student-distilled-v1` | `b0c78ca9f8a66f2bb166f963ee35f0da8c5a172b` | `79.98M` | **`4.3220`** |

---

## 4. Phase 6A — Domain Adaptation cho Teacher (`Qwen/Qwen3-0.6B-Base`)

**Lý do bắt buộc:** Ở trạng thái zero-shot, `Qwen/Qwen3-0.6B-Base` có `val_ppl = 6.53` trên `TinyStories` — **yếu hơn** cả Student 80M Tuần 3 (`4.43`) do chưa thích nghi miền truyện ngắn. Chưng cất từ một Teacher yếu hơn sẽ làm suy giảm chất lượng Student.

- **Cấu hình:** `450` bước × `32,768` tok/bước = **`14,745,600` tokens** (~3.25% của 1 epoch), `seed = 100` (tách biệt với `seed = 42` của Student), `lr = 5e-5 → 5e-6` cosine (`warmup = 50`), `fp32` master weights + `autocast(bfloat16)` + `activation_checkpointing` + chunked CE (`chunk_tokens = 256`).
- **Kết quả định lượng** (nguồn: [teacher_finetune_history.csv](../outputs/week06/teacher_finetune_history.csv)):

| Bước | Tokens đã học | LR | Train Loss | Val Loss (`204.8k` tok) | Val PPL ($\downarrow$) |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `0` | `0` | `0` | — | `1.8761` | `6.5278` |
| `150` | `4.92M` | `4.35e-5` | `1.4820` | `1.4600` | `4.3059` |
| `300` | `9.83M` | `1.91e-5` | `1.3770` | `1.3910` | `4.0187` |
| **`450`** | **`14.75M`** | **`5.00e-6`** | **`1.3752`** | **`1.3595`** | **`3.8942`** |

- **Nhận xét:** Teacher vượt Student (`4.43`) ngay từ bước `150` (`4.31`) và đạt **`3.8942`** ở bước `450` (**thấp hơn Student `-0.5373 PPL` / `-12.1%`**). `train_loss ≈ 1.35–1.37` khớp sát `val_loss = 1.3595`, xác nhận **không bị overfit**, giữ phân phối soft-label hiệu chuẩn tốt. Peak VRAM trên L4 sau vá `@torch.inference_mode()` và resume qua CPU chỉ là **`11,507 MB` (`11.24 GiB / 22.03 GiB`)**.
- **Biểu đồ:** [teacher_finetune_curve.png](../outputs/week06/teacher_finetune_curve.png).

---

## 5. Phase 6B — Pilot Tuning `(T, α)` trên từ vựng `151,936`

Tuân thủ yêu cầu lộ trình *"chỉ chốt hệ số sau bài thử nhỏ"*, ta chạy 4 cấu hình độc lập trên cùng `seed = 42`, `200` bước (`13.11M` tokens), `pilot_warmup_steps = 30`, `seqs_per_step = 128` (nguồn: [pilot_tuning.csv](../outputs/week06/pilot_tuning.csv) & [pilot_tuning.json](../outputs/week06/pilot_tuning.json)):

| Hạng | Cấu hình | $T$ | $\alpha$ | KL cuối | CE cuối | Val Loss | **Val PPL ($\downarrow$)** | Thời gian (L4, eager) | Ghi chú kỹ thuật |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`t1.0_a0.5`** | **`1.0`** | **`0.5`** | **`2.0589`** | **`3.3400`** | **`3.3980`** | **`29.90`** | **`1,785.7s` (`7,340 tok/s`)** | `autograd.Function` mới (**~2.0× nhanh hơn**) |
| 2 | `t1.5_a0.5` | `1.5` | `0.5` | `4.2110` | `3.5412` | `3.6044` | `36.76` | `3,527.9s` (`~3,715 tok/s`) | `grad_checkpoint` cũ |
| 3 | `t2.0_a0.5` | `2.0` | `0.5` | `5.8202` | `3.8715` | `3.9141` | `50.11` | `3,521.6s` (`~3,722 tok/s`) | `grad_checkpoint` cũ |
| 4 | `t2.0_a0.7` | `2.0` | `0.7` | `5.7924` | `4.0571` | `4.0913` | `59.82` | `3,508.0s` (`~3,736 tok/s`) | `grad_checkpoint` cũ |

**Phát hiện quan trọng trên LLM từ vựng lớn (`V = 151,936`):**
- Khác với bài toán phân loại ít lớp (Hinton 2015), trên từ vựng đa ngữ `151,936` của Qwen3 có hơn ~140k token không xuất hiện trong `TinyStories` (tiếng Trung, code, ký tự hiếm). Nâng $T$ lên `1.5` hay `2.0` làm phẳng phân phối và **rải xác suất sang đuôi 140k token nhiễu**, đồng thời hệ số $T^2$ (`2.25` hoặc `4.0`) khiến thành phần KL lấn át CE (ở `T=2.0`, `kl` khởi đầu `26.15` vs `ce = 12.03`).
- Giữ **$T = 1.0, \alpha = 0.5$** bảo toàn độ sắc nét phân phối tiếng Anh của Teacher, cân bằng `kl` (`10.70 → 2.06`) với `ce` (`12.03 → 3.34`), và **thắng áp đảo `-6.86 PPL` so với `T=1.5` và `-20.21 PPL` so với `T=2.0`**. Đây cũng là cấu hình được chọn cho Phase 6C.

---

## 6. Phase 6C — Full Knowledge Distillation (`4,600` bước) vs. Week 3 Baseline

Cả hai mô hình đều được huấn luyện từ khởi tạo ngẫu nhiên (`seed = 42`, cùng kiến trúc `79.98M`, cùng `65,536` tok/bước, cùng `lr = 6e-4 → 6e-5`, `warmup = 200`, tổng `301,465,600` tokens). Nguồn: [distill_history.csv](../outputs/week06/distill_history.csv) vs. [train_history.csv](../outputs/week03/train_history.csv).

### 6.1. Bảng đối chứng định lượng theo tiến độ huấn luyện

| Bước | Tokens | Week 3 Base (`val_ppl`) | **Week 6 Distilled (`val_ppl`)** | $\Delta$ PPL | KL Loss (Train) | CE Loss (Train) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `200` | `13.1M` | `26.7844` | **`25.6022`** | **`-1.1822`** | `1.8985` | `3.1786` |
| `400` | `26.2M` | `10.9332` | **`10.0881`** | **`-0.8451`** | `1.0169` | `2.3566` |
| `600` | `39.3M` | `7.9868` | **`7.3875`** | **`-0.5993`** | `0.7117` | `1.9568` |
| `1,000` | `65.5M` | `6.3334` | **`5.8902`** | **`-0.4431`** | `0.5212` | `1.7843` |
| `1,600` | `104.9M` | `5.4852` | **`5.1648`** | **`-0.3204`** | `0.4175` | `1.6542` |
| `2,200` | `144.2M` | `5.0626` | **`4.8181`** | **`-0.2445`** | `0.3473` | `1.6012` |
| `2,800` | `183.5M` | `4.7995` | **`4.6061`** | **`-0.1933`** | `0.3148` | `1.4865` |
| **`3,600`** | **`235.9M`** | `4.5705` | **`4.4251`** *(vượt mốc cuối Tuần 3!)* | **`-0.1453`** | `0.2822` | `1.4521` |
| `4,200` | `275.3M` | `4.4684` | **`4.3483`** | **`-0.1201`** | `0.2835` | `1.5017` |
| **`4,600`** | **`301.5M`** | **`4.4315`** | **`4.3220`** | **`-0.1095` (-2.47%)** | **`0.2696`** | **`1.4505`** |

### 6.2. Biểu đồ đối chứng

- **Biểu đồ toàn cục (Loss thành phần & Val PPL bước `200 → 4,600`):** [distill_loss_curve.png](../outputs/week06/distill_loss_curve.png)
- **Biểu đồ phân tích sâu (Pilot 4 cấu hình & Zoom hội tụ bước `1,000 → 4,600`):** [distill_val_ppl_zoom.png](../outputs/week06/distill_val_ppl_zoom.png)

### 6.3. Phân tích các chỉ số định lượng & Sức khỏe gradient

1. **Thắng toàn diện 23/23 mốc đánh giá:** Ở mọi mốc kiểm tra từ bước `200` đến `4,600`, mô hình chưng cất đều có `val_ppl` thấp hơn mô hình gốc Tuần 3.
2. **Hiệu quả dữ liệu (`-21.7%` tokens):** Tại bước `3,600` (`235.9M` tokens), `Distilled Student` đạt `4.4251` — đã vượt kết quả cuối cùng bước `4,600` (`301.5M` tokens, `4.4315`) của `Base Student`.
3. **Thu hồi `20.4%` khoảng cách Teacher–Student miễn phí khi inference:** Giảm từ `4.4315` xuống **`4.3220`** (`-0.1095` trên tổng khoảng cách `0.5373` giữa `4.4315` và Teacher `3.8942`) với **0 tham số tăng thêm** và **0 độ trễ suy luận tăng thêm**.
4. **Sức khỏe backpropagation & Khớp batch tuyệt đối:**
   - Peak VRAM trên L4 chỉ **`9,408.95 MB` (`9.19 GiB / 22.03 GiB`)**, tốc độ ổn định **`~7,950–8,025 tok/s`** với cả `student_compiled=True` và `teacher_compiled=True`.
   - `grad_norm` cuối ở các nhóm tầng rất cân bằng (`total=0.232`, `embed=0.072`, `layer_first=0.118`, `layer_last=0.048`, `self_attn=0.166`, `mlp=0.146`), Teacher được kiểm tra đóng băng liên tục (0 tham số có `grad`).
   - Tại đúng bước `4,500`, cả Tuần 3 (`gnorm=0.857`) và Tuần 6 (`gnorm=0.615`) đều gặp cùng 1 batch khó có bước nhảy `grad_norm` nhẹ — chứng minh `DeterministicChunkBatcher` đồng bộ chính xác từng batch xuyên qua 3 lần `--resume` (`2,750`, `3,500`, `4,250`) và soft-label giúp làm mượt biên độ gradient (`-28%`).

---

## 7. Đánh giá định tính: 5 mẫu sinh văn bản (Reload `best_hf`)

Sau khi nạp lại độc lập `best_hf` qua `AutoModelForCausalLM.from_pretrained()` với cùng 5 prompt cố định (`seed=42`, `temperature=0.8`, `top_p=0.9`, `max_new_tokens=80`) — nguồn: [outputs/week06/generation_samples.json](../outputs/week06/generation_samples.json) đối chiếu [outputs/week03/generation_samples.json](../outputs/week03/generation_samples.json):

| # | Prompt mở đầu | Số token sinh (Tuần 3 → Tuần 6) | Nhận xét định tính khách quan |
| :-: | :--- | :---: | :--- |
| **1** | *Once upon a time, there was a little girl named Lily who...* | `80 → 80` | Cốt truyện cứu chú chim mắc trên cây tự nhiên, liền mạch; **hết lỗi lặp** *"keep her toys safe and keep them safe"* như Tuần 3. |
| **2** | *One sunny morning, Tom and his small brown dog went to the park and...* | `80 → 76` *(dừng `<eos>`)* | Kết truyện trọn vẹn bằng `<eos>`, nhưng **còn lệch danh xưng** ở giữa (*"dog"* → *"his friend"* → *"his dog"*). |
| **3** | *Timmy wanted to build a tall tower with his red blocks, but...* | `80 → 80` | Biết dùng hội thoại nội tâm tự nhiên, nhưng **còn lệch đối tượng** (*"big chair"* → *"this ladder"*). |
| **4** | *In a quiet forest lived a friendly bear who loved to...* | `80 → 80` | Nhân vật thân thiện đúng văn phong, nhưng **còn lỗi lặp cụm từ** (*"from the colorful leaves to the colorful leaves"*). |
| **5** | *Mia found a shiny blue box under her bed. When she opened it,...* | `80 → 54` *(dừng `<eos>`)* | Câu chuyện ngắn gọn, kết thúc tròn trịa bằng `<eos>` (*"lucky charm from her mom's birthday"*), chỉ có 1 chi tiết chưa khớp bối cảnh (*"under her bed"* → *"when she got home"*). |

---

## 8. Đánh giá khách quan về Hạn chế & Đánh đổi

1. **Biên cải thiện cuối `-0.11 PPL` (`-2.47%`) là thật nhưng khiêm tốn:** Khoảng cách thu hẹp dần từ `-1.18` (bước 200) xuống `-0.11` (bước 4,600) do (i) **nút thắt dung lượng** của thân Transformer (`21.64M` tham số so với `58.34M` embedding) đã tiệm cận giới hạn biểu diễn trên `TinyStories`, và (ii) Teacher mới fine-tune nhẹ `450` bước (`val_ppl = 3.89`) nên trần cải thiện tối đa chỉ là `0.54 PPL`.
2. **Không xóa bỏ hoàn toàn lỗi suy luận logic của mô hình nhỏ:** Như phân tích ở mục 7, lỗi nhất quán đối tượng (entity drift) và lặp cục bộ vẫn xuất hiện rải rác do giới hạn kiến trúc `D=384, L=10`.
3. **Đánh đổi chi phí huấn luyện (Online Distillation Overhead):** Trên cùng NVIDIA L4, Tuần 3 đạt `~45,500 tok/s` (~`1.9` giờ), trong khi Tuần 6 (đã tối ưu `autograd.Function` + `torch.compile`) đạt `~7,950 tok/s` (~`10.5` giờ, đắt gấp **~5.7×** thời gian train) do phải chạy thêm forward Teacher `596M` và tính KL trên `V = 151,936`. Đổi lại, **chi phí lúc suy luận bằng 0**.

---

## 9. Kiểm chứng tự động & Bàn giao sang Tuần 7

- **Unit tests ([test_week06_distill.py](../tests/test_week06_distill.py)):** Toàn bộ **34/34 tests** (Tuần 2–6) pass `OK`, xác nhận:
  - `kl_loss < 1e-6` khi `student_logits == teacher_logits`.
  - `_ChunkedDistillationLossFn` khớp tuyệt đối PyTorch chuẩn cả forward lẫn `(loss / 4).backward()` trên cả `fp32` (`< 1e-5`) và `bf16` (`< 5e-4`) qua `T ∈ {1.0, 1.5, 2.0}`.
  - Teacher giữ nguyên bit-for-bit (`requires_grad=False`, `grad is None`, `use_cache=False`, `eval()`).
  - `evaluate_hf_causal_lm_val` chạy trong `@torch.inference_mode()`.
  - `--resume` lọc sạch dòng `step > resume_step` và nạp lại `best_hf` thành công.
- **Checklist Tuần 6 (theo `docs/roadmap_8_weeks.md`):**
  - [x] Script chạy ổn định, loss hữu hạn, gradient cập nhật Student mà không cập nhật Teacher.
  - [x] Thử nghiệm nhỏ (4 cấu hình Pilot) trước khi chốt siêu tham số `(T=1.0, α=0.5)`.
  - [x] Lưu checkpoint Student (`b0c78ca9...`) & Teacher (`e6fdcef7...`) trên Hugging Face Hub (Public) và giải thích rõ thông tin soft-label cung cấp.
- **Đầu vào sẵn sàng cho Tuần 7 (Kết hợp Distillation + Quantization):**
  - Lượng tử hóa `cacancap/mini-qwen3-80m-student-distilled-v1` (`b0c78ca9...`) bằng `GPTQ W4` và `BnB NF4` (cùng 256 mẫu calibration từ `train.bin` như Tuần 4), sau đó benchmark toàn bộ 4 nhóm Student (`Base BF16`, `Base Quant`, `Distilled BF16`, `Distilled Quant`) cùng mốc tham chiếu Teacher fine-tuned (`e6fdcef7...`) bằng chính `scripts/benchmark_models.py` của Tuần 5 trên NVIDIA L4.
