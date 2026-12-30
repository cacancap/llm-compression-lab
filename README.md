# LLM Compression Lab — Project I (IT3150)

Nghiên cứu và thực nghiệm có hệ thống về **nén Mô hình Ngôn ngữ Lớn (LLM)** bằng **Post-Training Quantization (PTQ)** và **Knowledge Distillation (KD)** trên kiến trúc tự xây dựng chuẩn `Qwen3ForCausalLM` (`Mini-Qwen3 ~80M`).

- **Học phần:** IT3150 — Đồ án I (Project I), Trường CNTT & TT (SOICT) — Đại học Bách khoa Hà Nội
- **Sinh viên thực hiện:** Nguyễn Xuân Sơn (`MSSV: 202416345`)
- **Giảng viên hướng dẫn:** ThS. Đỗ Tuấn Anh
- **Báo cáo tổng kết & Đề cương Đồ án chuyên ngành (PDF / LaTeX):** [reports/latex/main.pdf](reports/latex/main.pdf) | [reports/latex/main.tex](reports/latex/main.tex)

---

## Kết quả tiêu biểu (Benchmark đồng nhất 12 mô hình trên NVIDIA L4)

Toàn bộ mô hình được đánh giá trên cùng **`204,800` tokens** (`TinyStories validation`, `float32` loss), cùng `embed_dtype = torch.bfloat16`, greedy decode `128` token mới (`2` warm-up + `5` lượt đồng bộ GPU). Chi tiết thô tại [outputs/week07/benchmark_summary.csv](outputs/week07/benchmark_summary.csv).

| Cấu hình tiêu biểu | Bits | Val PPL ($\downarrow$) | $\Delta$ vs `Base BF16` | Param GPU (MB) | Avg VRAM B=1 (MB) | Decode B=1 (tok/s) | Decode B=8 (tok/s) | Ghi chú vai trò |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Teacher FT (BF16)` (`0.6B`) | 16 | **3.8951** | `-0.5367` | `1,136.88` | `1,157.29` | `26.57` | `206.18` | Teacher chuyên miền (Phase 6A) |
| `Teacher FT (NF4)` (`0.6B`) | 4 | **4.2050** | `-0.2268` | `506.88` | `532.50` | `18.61` | `141.07` | Tốt nhất về chất lượng ở mức ~550 MB VRAM |
| `Base BF16` (`80M`) | 16 | `4.4318` | `0.0000` | `152.55` | `162.52` | **72.42** | `550.14` | Mốc gốc tự train từ đầu (Tuần 3) |
| `Distilled BF16` (`80M`) | 16 | **4.3218** | **`-0.1100`** | `152.55` | `164.27` | `71.06` | **554.69** | Tốc độ & chất lượng cao nhất nhóm 80M |
| **`Distilled GPTQ W4`** (`80M`) | 4 | **4.3735** | **`-0.0583`** | `121.93` | `165.35` | `47.85` | `360.08` | **Chất lượng 4-bit & đĩa nhỏ nhất (`121.96 MB`, `9.3×` vs Teacher)** |
| **`Distilled NF4`** (`80M`) | 4 | **4.3900** | **`-0.0418`** | **121.61** | **132.80** | **51.97** | **408.66** | **Avg VRAM thấp nhất (`8.7×` vs Teacher), nhanh hơn `2.0–2.8×`** |

**4 phát hiện chính:**
1. **Hiệu ứng quy mô & nút thắt 73% Embedding:** Trên `Mini-Qwen3 (80M)`, `70` lớp Linear nén đúng `3.84×–4.00×`, nhưng bảng Embedding 16-bit (`151,936` từ = `111.28 MB`) chiếm `73%` mô hình nên tổng giảm `-20.1%`; khi nâng quy mô lên `Qwen3-0.6B`, nén 4-bit giảm tới `-55.4%` tham số và `-54.0%` Avg VRAM.
2. **Soft-Label KD trên từ vựng lớn (`V = 151,936`):** Nhiệt độ thấp **`T = 1.0, α = 0.5`** thắng áp đảo `T = 1.5/2.0` do tránh rò rỉ xác suất sang ~140k token ngoài miền; thắng `Base` ở `23/23` mốc đánh giá (`-21.7%` token huấn luyện, `0%` overhead suy luận).
3. **Tương tác `KD × PTQ` cộng tính gần trực giao:** Cả 3 bản `Distilled + 4-bit` đều vượt `Base BF16` chưa nén; `Distilled` hơi nhạy hơn rất nhẹ trước sai số làm tròn (không "miễn nhiễm"), nhưng `GPTQ W4` nhờ bù Hessian gần như triệt tiêu hoàn toàn độ nhạy tăng thêm (`+0.0517` vs `+0.0514`).
4. **Hiệu năng tối ưu trên NVIDIA L4:** Hàm mất mát giải tích `_ChunkedDistillationLossFn` (`torch.autograd.Function`, tính gradient `fp32` theo lát `1024` token) tăng tốc **2.0×** so với `grad_checkpoint` (`7,340` eager / `~7,960 tok/s` compiled, Peak VRAM `9.19 GiB`).

---

## Lộ trình & Tài liệu 8 tuần

| Tuần | Nội dung trọng tâm | Kế hoạch | Notebook | Báo cáo | Log & Biểu đồ |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | HF Ecosystem & GPT-2 Inference | [week01_plan.md](docs/week01_plan.md) | [week01_huggingface_basics.ipynb](notebooks/week01_huggingface_basics.ipynb) | [week01_report.md](reports/week01_report.md) | `outputs/week01/` |
| **2** | Tự cài đặt `Mini-Qwen3 (~80M)` | [week02_plan.md](docs/week02_plan.md) | [week02_qwen3_student.ipynb](notebooks/week02_qwen3_student.ipynb) | [model.py](src/llm_compression_lab/model.py) | `outputs/week02/` |
| **3** | Pretrain Baseline (`301.5M` tok) | [week03_plan.md](docs/week03_plan.md) | [week03_colab_train.ipynb](notebooks/week03_colab_train.ipynb) | [week03_report.md](reports/week03_report.md) | `outputs/week03/` |
| **4** | PTQ (`INT8`, `NF4`, `GPTQ`, `AWQ`) | [week04_plan.md](docs/week04_plan.md) | [week04_colab_quantize.ipynb](notebooks/week04_colab_quantize.ipynb) | [week04_report.md](reports/week04_report.md) | `outputs/week04/` |
| **5** | Benchmark & Scale Effect (`80M` vs `0.6B`) | [week05_plan.md](docs/week05_plan.md) | [week05_colab_benchmark.ipynb](notebooks/week05_colab_benchmark.ipynb) | [week05_report.md](reports/week05_report.md) | `outputs/week05/` |
| **6** | Knowledge Distillation (`0.6B → 80M`) | [week06_plan.md](docs/week06_plan.md) | [week06_colab_distill.ipynb](notebooks/week06_colab_distill.ipynb) | [week06_report.md](reports/week06_report.md) | `outputs/week06/` |
| **7** | Tổ hợp `KD + PTQ` (`12` mô hình) | [week07_plan.md](docs/week07_plan.md) | [week07_colab_combined.ipynb](notebooks/week07_colab_combined.ipynb) | [week07_report.md](reports/week07_report.md) | `outputs/week07/` |
| **8** | Báo cáo tổng kết & Đề cương ĐACN | [week08_plan.md](docs/week08_plan.md) | — | **[main.pdf](reports/latex/main.pdf)** (`LaTeX`) | [reproducibility.md](docs/reproducibility.md) |

---

## Cấu trúc thư mục

```text
llm-compression-lab/
├── configs/                 # Cấu hình JSON cố định cho từng tuần (week01..week07)
├── docs/                    # Lộ trình 8 tuần, kế hoạch tuần 1–8 & hướng dẫn tái lập
├── notebooks/               # Notebook tự học (Tuần 1–2) & chạy GPU Colab Pro (Tuần 3–7)
├── outputs/                 # Toàn bộ log JSON/CSV và biểu đồ PNG nhẹ (truy vết 100%)
├── reports/
│   ├── week01..07_report.md # Báo cáo chi tiết từng tuần
│   └── latex/               # Mã nguồn LaTeX chia module (XeLaTeX) & main.pdf tổng kết
├── scripts/                 # CLI scripts chạy train, quantize, benchmark, distill
├── src/llm_compression_lab/ # Gói Python tái sử dụng (model, data, train, quantize, benchmark, distill)
└── tests/                   # 37 unit tests tự động (Tuần 2–7)
```

---

## Bắt đầu nhanh & Kiểm chứng cục bộ (Windows PowerShell)

### 1. Chạy toàn bộ 37 unit tests (không yêu cầu dữ liệu lớn)
```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

### 2. Biên dịch Báo cáo tổng kết LaTeX (`XeLaTeX`)
Mở bất kỳ file `.tex` nào trong `reports/latex/` bằng VS Code (đã cài extension **LaTeX Workshop**) và nhấn **`Ctrl+S`**, hoặc chạy lệnh:
```powershell
Push-Location reports\latex
xelatex -synctex=1 -interaction=nonstopmode -file-line-error main.tex
xelatex -synctex=1 -interaction=nonstopmode -file-line-error main.tex
Pop-Location
```

### 3. Hướng dẫn tái lập đầy đủ trên Local & Google Colab Pro
Xem chi tiết môi trường, 7 `commit SHA` trên Hugging Face Hub Private, cấu trúc Google Drive và bộ lệnh từng tuần tại [docs/reproducibility.md](docs/reproducibility.md).

> **Quy tắc kho mã nguồn:** Không commit trọng số mô hình (`*.pt`, `*.safetensors`, `*.bin`), dữ liệu lớn hay access token vào Git.
