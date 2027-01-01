# Kế hoạch Tuần 8 — Báo cáo tổng kết Project I & Hướng dẫn tái lập

## Mục tiêu

Hoàn tất lộ trình 8 tuần của học phần **IT3150 — Project I (LLM Compression Lab)** bằng bộ sản phẩm tổng hợp cô đọng, chuẩn học thuật và tái lập đầy đủ:

1. **Báo cáo tổng kết Project I bằng LaTeX (`XeLaTeX`):**
   - Tổ chức chia module gọn gàng tại `reports/latex/` (`main.tex`, `preamble.tex`, `sections/00..06_*.tex`) theo trang bìa và phong cách chuẩn HUST–SOICT.
   - Cấu hình VS Code LaTeX Workshop (`.vscode/settings.json`) để nhấn **`Ctrl+S`** ở bất kỳ file `.tex` nào cũng tự động biên dịch lại `reports/latex/main.pdf` bằng `xelatex` (2 passes).
   - Mọi bảng số liệu, 7 `commit SHA` công khai trên Hugging Face Hub và 8 biểu đồ đều truy ngược trực tiếp tới `outputs/week01..07/`.
   - Tổng kết hạn chế khách quan, kết luận và hướng phát triển tiếp theo cô đọng ngay cuối Mục 5.
2. **Hướng dẫn tái lập & cập nhật tài liệu kho mã nguồn:**
   - Tạo [docs/reproducibility.md](reproducibility.md) ghi nhận đầy đủ môi trường Local/Colab, 7 HF Hub revisions và lệnh tái lập Tuần 1–8.
   - Cập nhật [README.md](../README.md) từ bản Tuần 1 lên tổng quan 8 tuần hoàn chỉnh.
   - Cập nhật [.gitignore](../.gitignore) bỏ qua file tạm biên dịch LaTeX (`.aux`, `.toc`, `.out`, `.synctex.gz`, ...) nhưng giữ `reports/latex/main.pdf`.

## Checklist hoàn thành

- [x] Tách nhánh `dev/week8` sạch từ `main` (sau PR #8 Tuần 7).
- [x] Cấu hình `.vscode/settings.json` (`xelatex` 2 passes tự biên dịch khi lưu) và cập nhật `.gitignore`.
- [x] Viết bộ mã nguồn LaTeX chia module trong `reports/latex/` bao phủ toàn diện thực nghiệm Tuần 1–7, thảo luận và hướng phát triển tiếp theo.
- [x] Biên dịch thành công `reports/latex/main.pdf` bằng `xelatex` (2 passes, 0 lỗi, 0 ảnh thiếu) và kiểm tra trực quan toàn bộ trang PDF.
- [x] Hoàn thiện `docs/reproducibility.md` và cập nhật `README.md`.
- [x] Chạy lại `37/37` unit tests (Tuần 2–7) xác nhận không có hồi quy.
