# Week 03 Report — Huấn luyện và Đánh giá Baseline `Mini-Qwen3`

## 1. Objective

Huấn luyện từ đầu (from scratch) kiến trúc `Mini-Qwen3 (~80M)` chuẩn `Qwen3ForCausalLM` trên bộ dữ liệu nhỏ có giấy phép rõ ràng, kiểm chứng pipeline bằng overfit 1 batch trên GPU local trước khi huấn luyện đầy đủ trên Google Colab Pro, tải lại checkpoint `safetensors` độc lập để sinh văn bản, và đối chiếu cơ chế Attention + Backpropagation với mã nguồn.

## 2. Dataset, Tokenizer & Split Hygiene

- **Dataset**: `roneneldan/TinyStories` (giấy phép `CDLA-Sharing-1.0`).
- **Tách dữ liệu**: Sử dụng đúng hai split độc lập `train` và `validation` **trước khi** ghép chuỗi bằng `eos_token_id = 151643` và cắt cửa sổ cố định `seq_len = 512`.
  - Với mỗi cửa sổ `[t_0, t_1, ..., t_512]`: `input = [t_0 .. t_511]`, `target = [t_1 .. t_512]`.
  - Cache nhị phân lưu theo kiểu **`np.uint32`** (bắt buộc vì `vocab_size = 151,936 > 65,535`, tránh tràn số của `uint16`).
- **Tập Calibration cho Tuần 4 & 7**: Trích cố định `512` cửa sổ (`seed = 42`) từ `train.bin` (`calib_indices.json`), tuyệt đối không dùng `validation`.
- **Tokenizer**: `Qwen/Qwen3-0.6B-Base` (`len(tokenizer) = 151,669`; bảng embedding của model đệm chuẩn Qwen3 thành `151,936`).
- **Thống kê thực tế** (nguồn: [dataset_meta.json](../outputs/week03/dataset_meta.json)):
  - **Train**: `2,119,719` truyện — **`453,271,091` tokens**.
  - **Validation**: `21,990` truyện — **`4,563,985` tokens**.

## 3. Overfit Sanity Check (RTX 4060 Local)

- **Bằng chứng**: [overfit_check.json](../outputs/week03/overfit_check.json)
- **Cấu hình**: `batch_size = 2`, `seq_len = 128`, `150` bước, `bfloat16`, `lr = 1e-3`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU`.
- **Kết quả thực đo**:
  - `initial_loss`: `12.0757` → `step 24`: `2.0227` → `step 49`: `0.0178` → **`final_loss (step 149)`: `0.00068`**.
  - Thời gian chạy: `9.36` giây | Peak VRAM: `1,606.34 MB` (~1.57 GB / 8 GB).
  - Gradient norms cuối (`total = 9.65e-4`, `embed_tokens = 8.21e-4`, `layer_first = 1.99e-5`, `layer_last = 7.08e-6`): toàn bộ hữu hạn, xác nhận pipeline forward/loss/backward/optimizer không có lỗi trước khi lên Colab Pro.

## 4. Full Training Configuration & Environment (Colab Pro)

- **Mô hình**: `Mini-Qwen3` (`79,979,648` tham số: `58,343,424` embedding + `21,636,224` thân Transformer 10 tầng, `tie_word_embeddings = True`).
- **Siêu tham số** ([week03.json](../configs/week03.json)):
  - `seq_len = 512`, `micro_batch_size = 8`, `grad_accum_steps = 16` → `128` chuỗi/bước (`65,536` tokens/bước).
  - `max_steps = 4,600` → **`301,465,600` tokens** (~66.5% của 1 epoch `TinyStories`, không lặp dữ liệu).
  - Optimizer `AdamW`: `lr = 6e-4 -> 6e-5` (linear warmup `200` bước + cosine decay), `weight_decay = 0.1` chỉ áp lên ma trận Linear 2D trong thân Transformer (`0.0` cho `embed_tokens` và `RMSNorm`), `grad_clip = 1.0`.
  - Độ chính xác & tối ưu: `bfloat16`, SDPA (FlashAttention), `torch.compile` (tách riêng `raw_model` để lưu checkpoint sạch, không dính tiền tố `_orig_mod.`).
- **Môi trường & Đóng băng phiên bản** (nguồn: [run_summary.json](../outputs/week03/run_summary.json)):
  - GPU: `NVIDIA L4` (24 GB VRAM) trên Google Colab Pro.
  - Tổng thời gian: `6,845.2` giây (~1 giờ 54 phút 05 giây), tốc độ ổn định `~45,500–45,800 tok/s`.
  - Peak VRAM: `8,388.22 MB` (~8.19 GB — vượt giới hạn 8 GB của RTX 4060 Laptop).
  - **Hugging Face Hub Repo (Public)**: `cacancap/mini-qwen3-80m-student-base-v1`
  - **Hugging Face Revision (commit SHA)**: `4d54f659cc157e45a4334ca87c5fabba8beb0b37`

## 5. Results & Teacher Reference

| Mô hình | Tokens đã thấy / Eval | Val Loss | Val Perplexity | Nguồn bằng chứng |
| --- | --- | ---: | ---: | --- |
| `Mini-Qwen3 (~80M)` — khởi tạo ngẫu nhiên | Step 1 | ~12.03 (train) | ~151,936 (lý thuyết) | [train_history.csv](../outputs/week03/train_history.csv) |
| `Mini-Qwen3 (~80M)` — Step 200 (hết warmup) | 13.1M train tokens | 3.2878 | 26.78 | [train_history.csv](../outputs/week03/train_history.csv) |
| `Mini-Qwen3 (~80M)` — Step 1,000 | 65.5M train tokens | 1.8458 | 6.33 | [train_history.csv](../outputs/week03/train_history.csv) |
| **`Mini-Qwen3 (~80M)` — Best (`student-base-v1`, Step 4,600)** | **301.5M train tokens** | **1.4887** | **4.43** | [run_summary.json](../outputs/week03/run_summary.json) |
| `Qwen/Qwen3-0.6B-Base` (Zero-shot Teacher Reference) | 204,800 val tokens | 1.8762 | 6.53 | [teacher_baseline.json](../outputs/week03/teacher_baseline.json) |

- **Đường cong Train/Validation Loss**: [loss_curve.png](../outputs/week03/loss_curve.png) (dữ liệu thô: [train_history.csv](../outputs/week03/train_history.csv)).
- **Nhận xét hội tụ**:
  - Toàn bộ **23/23 mốc đánh giá** (mỗi 200 bước từ 200 đến 4,600) đều lập kỷ lục `best_val_loss` mới liên tục.
  - Ở bước 4,600, `train_loss = 1.4734` và `val_loss = 1.4887` bám cực sát nhau → **không có overfitting**.
  - **Phát hiện quan trọng cho Tuần 6 (Knowledge Distillation)**: Do `Qwen/Qwen3-0.6B-Base` là mô hình tổng quát (zero-shot `val_ppl = 6.53` trên `TinyStories`), còn Student 80M học chuyên biệt đã đạt `val_ppl = 4.43`, nên ở Tuần 6 cần **fine-tune nhẹ Teacher `Qwen3-0.6B-Base` trên cùng `train.bin`** trước khi thực hiện soft-label distillation để Teacher thực sự mạnh vượt trội hơn Student.

## 6. Generation Samples & Limitations

Checkpoint `best_hf` (`safetensors`) đã được nạp lại độc lập bằng `AutoModelForCausalLM.from_pretrained()` và sinh 5 mẫu với `max_new_tokens = 80`, `temperature = 0.8`, `top_p = 0.9` (nguồn: [generation_samples.json](../outputs/week03/generation_samples.json)):

| STT | Prompt | Phần sinh tiêu biểu (tóm lược) | Nhận xét chất lượng & hạn chế |
| ---: | --- | --- | --- |
| 1 | `Once upon a time, there was a little girl named Lily who` | *"...loved to play outside. One day, she found a pretty flower... saw a boy crying... Lily remembered her mom telling her that she should keep her toys safe and keep them safe."* | Đúng ngữ pháp, có mạch truyện và chia đoạn rõ; lặp cụm nhỏ *"keep her toys safe and keep them safe"*. |
| 2 | `One sunny morning, Tom and his small brown dog went to the park and` | *"...saw a big tree with a swing... He asked his dog, \"Can you help me swing?\" His dog barked and said, \"Yes, I can help you!\"... Tom pushed the swing, and his dog sat on the seat."* | Dùng dấu ngoặc kép hội thoại chuẩn; hạn chế logic nhẹ kiểu truyện thiếu nhi (chó biết nói, Tom lại đẩy xích đu cho chó ngồi). |
| 3 | `Timmy wanted to build a tall tower with his red blocks, but` | *"...he didn't have a ruler... As he walked through the park, he saw a group of kids playing with a big, red ball. Timmy asked if he could play too..."* | Câu trôi chảy nhưng hơi trôi chủ đề ở đoạn 2 (đang tìm thước đo chuyển sang xin chơi bóng). |
| 4 | `In a quiet forest lived a friendly bear who loved to` | *"...bake. He would always ask the other animals for help, but never let them know. One day, the bear decided to bake a special treat... took out a special mixer."* | Bám chủ đề làm bánh tốt; hơi mâu thuẫn ngữ nghĩa nhỏ ở câu đầu (*"ask... for help, but never let them know"*). |
| 5 | `Mia found a shiny blue box under her bed. When she opened it,` | *"...she found a tiny, beautiful jewel... \"Mom, look at my pretty jewel!\" Mia said. Her mom smiled and said, \"That's a very pretty jewel, Mia! Let's go show it to your friend, Sam.\""* | Mạch truyện, đối thoại và tên nhân vật giữ nhất quán xuất sắc từ đầu tới cuối. |

**Hạn chế chung**:
- Mô hình chỉ được huấn luyện trên `TinyStories` nên chỉ mạnh ở văn phong truyện ngắn tiếng Anh đơn giản, không có tri thức tổng quát ngoài miền dữ liệu này.
- Ở một vài đoạn dài hơn 40–60 token bắt đầu có dấu hiệu trôi chủ đề nhẹ hoặc lặp cụm từ nhỏ do thân Transformer nhỏ (`21.6M` tham số).
- Cả 5 mẫu đều dừng giữa câu vì giới hạn cứng `max_new_tokens = 80`.

## 7. Attention & Backpropagation Analysis

- **Đối chiếu Attention ([attention_heatmap.png](../outputs/week03/attention_heatmap.png))**:
  - Ở cả **Layer 0** và **Layer 9** (Head 0, prompt *"Once upon a time, there was a little girl named Lily who"*), toàn bộ nửa tam giác trên đều có trọng số chính xác bằng **`0.0`**, xác nhận trực quan cơ chế **Causal Mask** ngăn nhìn token tương lai.
  - **Layer 0** tập trung vào quan hệ cục bộ sát đường chéo (`"a" → "upon"`, `"was" → "there"`, `"Lily" → "Lily"`).
  - **Layer 9** học được cấu trúc ngữ nghĩa xa hơn: hình thành cột neo ngữ cảnh tại `"was"` cho cụm `"a little girl"`, và đặc biệt đại từ quan hệ **`"who"` ở cuối câu chú ý ngược chính xác về đúng chủ ngữ `"girl"` và `"Lily"`**.
- **Đối chiếu Backpropagation & Gradient Flow ([train_history.csv](../outputs/week03/train_history.csv))**:
  - Cross-entropy loss tính độc lập trên từng vị trí token rồi lấy trung bình; `loss.backward()` lan truyền gradient ổn định qua 10 tầng nhờ **Pre-Norm (`RMSNorm`) + Residual + `QK-Norm`**.
  - Trong 250 bước đầu (giai đoạn warmup), `clip_grad_norm_(max_norm=1.0)` chủ động giữ chuẩn gradient tổng sau clip ở `1.0`; từ bước 300 trở đi gradient giảm tự nhiên và ổn định quanh `~0.33–0.35`.
  - Tại bước 4,600: `grad_norm_total = 0.3506`, `embed_tokens = 0.1186`, `layer_first = 0.1745`, `layer_last = 0.0732`, `self_attn = 0.2372`, `mlp = 0.2292` — toàn bộ cùng bậc độ lớn, không có hiện tượng vanishing hay exploding gradient.
