# Thư mục Bài luận Mẫu Kiểm thử & Demo (`demo_samples/` — `T6.1`)

Bộ dữ liệu mẫu gồm **15 tệp** (12 bài luận hợp lệ đa định dạng `.txt`/`.docx`/`.pdf` + 3 tệp ngoại lệ bắt buộc) dùng cho kiểm thử nghiệm thu **QA-01 → QA-08** và trình diễn trực tiếp trên PyCharm (`python main.py`).

Toàn bộ 10 bài ASAP được trích từ **Fold 4 (tập đánh giá độc lập chưa từng dùng để huấn luyện mô hình triển khai `models/deberta_aes_onnx/`)**, kết hợp 2 bài **Đề tự do (Cross-Prompt)** và 3 tệp kiểm thử ngoại lệ. Bảng đối chiếu đầy đủ nằm tại [demo_manifest.csv](./demo_manifest.csv).

## Danh sách 15 tệp mẫu

| # | Tên tệp | Định dạng | Đề bài / Loại | Phân loại chất lượng | Số từ | Điểm gốc ASAP | Điểm `DeBERTa-v3` ONNX (0–10 / ASAP) | Kết quả kỳ vọng |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `01_set1_weak_computers.txt` | `.txt` | `ASAP_1` | Yếu (Weak) | 122 | `4/12` | `3.3` (`5/12`) | `PASS` |
| 2 | `02_set1_good_computers.txt` | `.txt` | `ASAP_1` | Giỏi (Excellent) | 503 | `12/12` | `9.3` (`11/12`) | `PASS` |
| 3 | `03_set2_average_censorship.docx` | `.docx` | `ASAP_2` | Trung bình (Average) | 305 | `3/6` | `5.2` (`4/6`) | `PASS` |
| 4 | `04_set2_excellent_censorship.docx` | `.docx` | `ASAP_2` | Giỏi (Excellent) | 520 | `5/6` | `8.0` (`5/6`) | `PASS` |
| 5 | `05_set3_average_cyclist.pdf` | `.pdf` | `ASAP_3` | Khá (Good) | 125 | `2/3` | `8.8` (`3/3`) | `PASS` |
| 6 | `06_set4_weak_hibiscus.txt` | `.txt` | `ASAP_4` | Yếu (Weak) | 65 | `0/3` | `1.7` (`1/3`) | `PASS` |
| 7 | `07_set5_good_memoir.docx` | `.docx` | `ASAP_5` | Khá – Tốt (Good) | 153 | `3/4` | `8.9` (`4/4`) | `PASS` |
| 8 | `08_set6_excellent_dirigible.pdf` | `.pdf` | `ASAP_6` | Giỏi (Excellent) | 202 | `4/4` | `8.7` (`3/4`) | `PASS` |
| 9 | `09_set7_good_patience.txt` | `.txt` | `ASAP_7` | Khá – Tốt (Good) | 251 | `24/30` | `7.1` (`21/30`) | `PASS` |
| 10 | `10_set8_long_sliding_window.pdf` | `.pdf` | `ASAP_8` | Bài dài Sliding Window (`2` cửa sổ) | 848 | `41/60` | `6.3` (`38/60`) | `PASS` |
| 11 | `11_free_prompt_ai_education_strong.docx` | `.docx` | Đề tự do | Giỏi — Học thuật (AI trong giáo dục) | 256 | — | `8.1` (`-`) | `PASS` |
| 12 | `12_free_prompt_social_media_weak.pdf` | `.pdf` | Đề tự do | Yếu – TB — Nhiều lỗi ngữ pháp | 124 | — | `4.8` (`-`) | `PASS` |
| 13 | `13_scanned_image_only.pdf` | `.pdf` | Ngoại lệ | PDF ảnh quét (0 ký tự text layer) | 0 | — | — | Bắt lỗi `PDF ảnh quét` |
| 14 | `14_empty_sample.txt` | `.txt` | Ngoại lệ | Tệp rỗng 0 byte | 0 | — | — | Bắt lỗi `tệp rỗng` |
| 15 | `15_unsupported_format.png` | `.png` | Ngoại lệ | Ảnh PNG sai định dạng | 0 | — | — | Bắt lỗi `sai định dạng` |

## Gợi ý chọn tệp cho từng kịch bản QA & Demo

- **QA-02 (Chấm đơn lẻ — Đề ASAP):** Dùng `02_set1_good_computers.txt` (giỏi, `12/12`) và `01_set1_weak_computers.txt` (yếu, `4/12`) với đề `Set 1 — Effects of Computers on People`.
- **QA-03 (Chấm đơn lẻ — Đề tự do + `.docx`/`.pdf`):** Dùng `11_free_prompt_ai_education_strong.docx` và `12_free_prompt_social_media_weak.pdf` với tùy chọn `Đề tự do (Cross-prompt)`.
- **Demo Sliding Window (Bài > 768 token):** Dùng `10_set8_long_sliding_window.pdf` (848 từ, tự kích hoạt 2 cửa sổ căn lề phải `768/384`).
- **QA-04 (Chấm hàng loạt hỗn hợp 15 tệp):** Ở Tab 2, chọn **"Chọn cả thư mục"** → trỏ vào `demo_samples/` (hoặc chọn toàn bộ 15 tệp): 12 bài hợp lệ chấm thành công, 3 tệp lỗi (`13`, `14`, `15`) hiển thị rõ nguyên nhân tiếng Việt mà không làm gián đoạn lô.
