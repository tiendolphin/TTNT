# Báo cáo Đánh giá Chất lượng Nhận xét & Gợi ý Sửa (`T6.3`)

> **Chế độ thực thi gần nhất:** `fallback` (`0` bài `Gemini AI` · `40` bài `Local Fallback`)  
> **Tập mẫu đánh giá:** **40 bài luận thật** phân tầng đều từ **Fold 4 held-out** (`5` bài/bộ đề × `8` bộ đề ASAP, trải đều từ mức Yếu → Giỏi, chưa từng nằm trong tập huấn luyện mô hình triển khai).  
> **Bảng chi tiết 40 bài chuẩn Excel:** [t6_3_gemini_qualitative_eval.csv](./t6_3_gemini_qualitative_eval.csv)

---

## 1. Kết quả Định lượng trên 40 Bài luận Mẫu

| Chỉ số kiểm định | Kết quả đo được | Mục tiêu / Ý nghĩa |
| :--- | :---: | :--- |
| Số bài đánh giá (Fold 4 held-out, 8 bộ đề) | **40 / 40** | 5 bài/Set × 8 Sets (phân vị `8%–92%`) |
| Sai số MAE điểm DeBERTa-v3 ONNX trên 40 mẫu | **`0.89` điểm/10** | Khớp sát độ chính xác OOF toàn tập (`0.92`) |
| Thời gian chấm điểm DeBERTa-v3 ONNX TB | **`535 ms/bài`** | Chạy cục bộ `ONNX-CPU`, không cần GPU |
| Thời gian sinh nhận xét TB (`fallback`) | **`1.2 ms/bài`** | Nhanh, không làm treo giao diện |
| Tỷ lệ hợp lệ cấu trúc JSON/Schema 4 mục | **`40/40` (100%)** | Đủ Tổng quan + Ngữ pháp + Từ vựng + Mạch lạc |
| Độ khớp khung mức điểm (`band_aligned_auto`) | **`40/40` (100%)** | Nhận xét nhất quán với điểm số DeBERTa-v3 |
| Tỷ lệ bao phủ đủ 3 tiêu chí thành phần | **`40/40` (100%)** | Đề cập đủ Grammar, Vocabulary, Coherence |
| Tỷ lệ trích dẫn câu gốc không bịa lỗi | **N/A (chế độ Local Fallback không trích lỗi câu chi tiết)** | Kiểm chứng `original_text in essay_text` |

### Phân bố 40 bài theo 4 khung chất lượng (DeBERTa-v3 ONNX)

| Khung mức điểm | Số bài | Tỷ lệ |
| :--- | :---: | :---: |
| Cần cải thiện nhiều | 8 | 20.0% |
| Trung bình – Khá | 14 | 35.0% |
| Khá – Tốt | 12 | 30.0% |
| Tốt – Xuất sắc | 6 | 15.0% |

---

## 2. Phân tích Cơ chế Score-Grounded Prompting & Trạng thái Live Gemini API

- **Kiểm chứng cơ chế bảo vệ của `FeedbackEngine` (đã pass 5/5 unit test ở `test_m4_modules.py`):**
  - Khóa cứng 4 điểm DeBERTa-v3 trong system instruction (`temperature = 0.2`, `response_mime_type = application/json`, timeout cứng `15s`, `attempts = 1`).
  - Chống *prompt injection* nằm trong bài làm học sinh và tự lọc mọi mục `suggestions` có `criterion` ngoài `{grammar, vocabulary, coherence}`.
  - Đảm bảo **100% tính sẵn sàng Offline**: khi không có `GEMINI_API_KEY`, ngắt mạng, timeout hoặc gặp HTTP 429, hệ thống tự động sinh nhận xét `Local Fallback` theo 4 khung điểm kèm số liệu ngôn ngữ thực tế (`word_count`, `sentence_count`, `avg_sentence_length`, `TTR`) trong `< 1 ms/bài`.

> [!IMPORTANT]
> **Trạng thái gọi Live Gemini API:** Máy hiện tại chưa cấu hình `GEMINI_API_KEY` trong tệp `.env`, vì vậy bảng 40 bài hiện ghi nhận **100% kết quả thực tế từ `DeBERTa-v3 ONNX INT8` + `Local Fallback`** (tuyệt đối không giả lập hay tự bịa phản hồi Gemini). Ngay khi nhập `GEMINI_API_KEY` hợp lệ vào `.env`, chạy đúng 1 lệnh sau để hoàn tất đánh giá **40/40 mẫu Live Gemini** (~2.5 phút) và cập nhật tự động lại chính bảng CSV & báo cáo này:
> ```powershell
> .venv\Scripts\python.exe training/eval_feedback_t63.py --mode gemini --delay 3.5
> ```

## 3. Mẫu Minh họa Kết quả (Trích từ Bảng 40 Bài)

| Essay ID | Set | Điểm gốc | DeBERTa ONNX (0–10) | Nguồn nhận xét | Tóm tắt nhận xét sinh ra |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `620` | `ASAP_1` | `7/12` (`5.0`) | **`4.7`** (G:`5.2`, V:`4.7`, C:`4.9`) | `Local Fallback` | Bài luận đạt mức Trung bình – Khá (4.7/10), đã truyền tải được ý chính nhưng vẫn còn khoảng trống để diễn đạt tự nhiên và chặt chẽ h... |
| `824` | `ASAP_1` | `9/12` (`7.0`) | **`7.2`** (G:`4.3`, V:`4.6`, C:`5.4`) | `Local Fallback` | Bài luận đạt mức Khá – Tốt (7.2/10), nội dung khá thuyết phục và kiểm soát tốt các tiêu chí ngôn ngữ cơ bản. Độ dài hiện tại: 485 từ... |
| `6657` | `ASAP_3` | `3/3` (`10.0`) | **`9.1`** (G:`6.0`, V:`6.2`, C:`7.2`) | `Local Fallback` | Bài luận đạt mức Tốt – Xuất sắc (9.1/10), trình bày sắc sảo, lập luận vững và thể hiện khả năng viết tiếng Anh nổi bật. Độ dài hiện ... |
| `12373` | `ASAP_5` | `4/4` (`10.0`) | **`8.7`** (G:`8.5`, V:`8.4`, C:`7.8`) | `Local Fallback` | Bài luận đạt mức Tốt – Xuất sắc (8.7/10), trình bày sắc sảo, lập luận vững và thể hiện khả năng viết tiếng Anh nổi bật. Độ dài hiện ... |
| `18943` | `ASAP_7` | `24/30` (`8.0`) | **`7.0`** (G:`9.0`, V:`8.7`, C:`9.0`) | `Local Fallback` | Bài luận đạt mức Khá – Tốt (7.0/10), nội dung khá thuyết phục và kiểm soát tốt các tiêu chí ngôn ngữ cơ bản. Độ dài hiện tại: 154 từ... |
| `21325` | `ASAP_8` | `45/60` (`7.5`) | **`8.4`** (G:`7.9`, V:`8.3`, C:`8.5`) | `Local Fallback` | Bài luận đạt mức Tốt – Xuất sắc (8.4/10), trình bày sắc sảo, lập luận vững và thể hiện khả năng viết tiếng Anh nổi bật. Độ dài hiện ... |
