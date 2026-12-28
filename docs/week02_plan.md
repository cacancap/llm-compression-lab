# Kế hoạch tuần 2 — Cài đặt kiến trúc Transformer nhỏ (chuẩn Qwen3ForCausalLM)

## Mục tiêu và đầu ra

Tự cài đặt từ đầu kiến trúc Transformer decoder-only chuẩn **`Qwen3ForCausalLM`** (tham chiếu `Qwen/Qwen3-0.6B-Base`) bằng PyTorch để hiểu rõ từng thành phần qua code và quan sát shape thực tế của tensor.

**Đầu ra của tuần 2 (theo 2 giai đoạn):**
1. **Giai đoạn tự học & thử nghiệm trong notebook** (`notebooks/week02_qwen3_student.ipynb`):
   - Thử nghiệm riêng từng khối: `RMSNorm`, `RoPE`, `GQA + QK-Norm + Causal Mask`, `SwiGLU MLP`, ghép `MiniQwen3Model`.
   - Kiểm tra forward pass, causal mask invariance, `backward()` và đối chiếu logits với `transformers.Qwen3ForCausalLM`.
   - Lưu bằng chứng kiểm chứng vào `outputs/week02/forward_check.json`.
   - Chạy `scripts/check_colab_quant_compat.py` trên Google Colab (Linux + CUDA) để xác nhận sớm khả năng lượng tử hóa `Qwen3ForCausalLM` cho Tuần 4.
2. **Giai đoạn đóng gói tái sử dụng** (thực hiện sau khi đã nắm chắc từng khối trong notebook):
   - Chuyển code hoàn chỉnh vào `src/llm_compression_lab/model.py` (kèm hàm xuất `safetensors` / `config.json` chuẩn Hugging Face).
   - Bổ sung bộ unit test tự động trong `tests/test_week02_model.py`.

## Checklist

- [x] Cập nhật `.gitignore` để đồng bộ log nhẹ (`*.json`, `*.csv`, `*.png`, `*.md`, `*.txt`) trong `outputs/` và chặn toàn cục file trọng số/checkpoint nặng.
- [x] Chốt cấu hình `Mini-Qwen3` (~80M) trong `configs/week02.json`.
- [x] Chuẩn bị script `scripts/check_colab_quant_compat.py` kiểm tra sớm tương thích Quantization trên Colab.
- [x] Tạo notebook thực hành từng khối `notebooks/week02_qwen3_student.ipynb`.
- [x] Chạy xong từng phần trong `notebooks/week02_qwen3_student.ipynb`, quan sát được shape và giải thích vai trò từng khối.
- [x] Kiểm chứng forward trả về `[B, T, V]` không `NaN/Inf`, causal mask bất biến ở `eval()`, `backward()` không lỗi, và logits khớp `transformers.Qwen3ForCausalLM` (`max_abs_diff = 0.0`, lưu ở `outputs/week02/forward_check.json`).
- [x] Chạy `scripts/check_colab_quant_compat.py` trên Colab L4 và lưu `outputs/week02/colab_quant_compat.json` (`ok` cho `Qwen3ForCausalLM`, `bitsandbytes`, `llmcompressor`).
- [x] Đóng gói model vào `src/llm_compression_lab/model.py` và thêm unit test `tests/test_week02_model.py`.

## Cấu hình Mini-Qwen3 đã chốt (`configs/week02.json`)

| Tham số | Giá trị | Lý do thiết kế |
| --- | --- | --- |
| `vocab_size` | `151936` | Khớp tuyệt đối tokenizer `Qwen/Qwen3-0.6B-Base` để Tuần 6 distill trực tiếp |
| `hidden_size` ($D$) | `384` | Chia hết cho `128` (`3 × 128`) — tương thích `group_size=128` của GPTQ/AWQ |
| `num_hidden_layers` ($L$) | `10` | Thân Transformer ~21.6M tham số + embedding ~58.3M → tổng ~80.0M |
| `num_attention_heads` ($H_q$) | `6` | `6 × 64 = 384` |
| `num_key_value_heads` ($H_{kv}$) | `2` | Grouped-Query Attention (tỉ lệ 3:1), `kv_dim = 128` (chia hết cho `128`) |
| `head_dim` | `64` | Chuẩn tối ưu cho RoPE, QK-Norm và SDPA |
| `intermediate_size` | `1536` | Chia hết cho `128` (`12 × 128`) cho SwiGLU MLP |
| `max_position_embeddings` | `512` | Độ dài ngữ cảnh gọn nhẹ, tiết kiệm VRAM logits ở Tuần 3 & 6 |
| `attention_bias` | `false` | Đúng chuẩn Qwen3 (không dùng bias ở Q/K/V/O) |
| `tie_word_embeddings` | `true` | Chia sẻ trọng số `embed_tokens` và `lm_head` để giảm đáng kể dung lượng |

## Hướng dẫn chạy nhanh

### 1. Trên máy local (VS Code + Conda `llm-compression-lab` + RTX 4060)
1. Mở [week02_qwen3_student.ipynb](../notebooks/week02_qwen3_student.ipynb) trong VS Code.
2. Chọn kernel **`llm-compression-lab`** (Python 3.11.18).
3. Chạy tuần tự từng phần từ Phần 0 đến Phần 7 để tự quan sát shape và thay đổi tham số thử nghiệm.
4. Sau khi nghịch xong, chạy **Restart Kernel → Run All** rồi lưu (`Ctrl+S`) để chốt `outputs/week02/forward_check.json`.

### 2. Kiểm tra sớm Quantization trên Google Colab (Linux + CUDA)
1. Mở Colab (khuyến nghị chọn GPU **L4**, hoặc T4 để thử nhanh), clone/pull repo từ GitHub vào `/content/llm-compression-lab`.
2. Cài các thư viện lượng tử hóa kế nhiệm `AutoGPTQ`/`AutoAWQ` hỗ trợ `Qwen3ForCausalLM`:
   ```bash
   pip install -q -U bitsandbytes accelerate gptqmodel llmcompressor
   ```
3. Chạy kiểm tra tương thích:
   ```bash
   python scripts/check_colab_quant_compat.py
   ```
   *(Tùy chọn thêm `--run-gptq` hoặc `--run-awq` để chạy smoke test lượng tử hóa 4-bit thực tế trên model `Qwen3ForCausalLM` siêu nhỏ.)*
4. Xem kết quả ở `outputs/week02/colab_quant_compat.json` và commit/push file JSON này về GitHub để đồng bộ với máy local.

## Hoàn thành khi

- Giải thích được sự khác biệt giữa tensor ảnh `[B, C, H, W]` và chuỗi token `[B, T]` → `[B, T, D]` → `[B, T, V]`.
- Giải thích được vai trò của `RMSNorm`, `RoPE`, `GQA`, `QK-Norm`, `SwiGLU`, `Causal Mask` và `weight tying`.
- Có đầy đủ `outputs/week02/forward_check.json` và `outputs/week02/colab_quant_compat.json`.
- Sẵn sàng đóng gói vào `src/llm_compression_lab/model.py` và bước sang Tuần 3 (huấn luyện baseline).
