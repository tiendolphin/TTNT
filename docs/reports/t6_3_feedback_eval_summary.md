# Báo cáo Đánh giá Chất lượng Nhận xét & Gợi ý Sửa (`T6.3`)

> **Chế độ thực thi gần nhất:** `gemini` — model `gemini-3.5-flash-lite` (`39` bài `Gemini AI` · `1` bài `Local Fallback`)  
> **Tập mẫu đánh giá:** **40 bài luận thật** phân tầng đều từ **Fold 4 held-out** (`5` bài/bộ đề × `8` bộ đề ASAP, trải đều từ mức Yếu → Giỏi, chưa từng nằm trong tập huấn luyện mô hình triển khai).  
> **Bảng chi tiết 40 bài chuẩn Excel:** [t6_3_gemini_qualitative_eval.csv](./t6_3_gemini_qualitative_eval.csv)

---

## 1. Kết quả Định lượng trên 40 Bài luận Mẫu

| Chỉ số kiểm định | Kết quả đo được | Mục tiêu / Ý nghĩa |
| :--- | :---: | :--- |
| Số bài đánh giá (Fold 4 held-out, 8 bộ đề) | **40 / 40** | 5 bài/Set × 8 Sets (phân vị `8%–92%`) |
| Sai số MAE điểm DeBERTa-v3 ONNX trên 40 mẫu | **`0.89` điểm/10** | Khớp sát độ chính xác OOF toàn tập (`0.92`) |
| Thời gian chấm điểm DeBERTa-v3 ONNX TB | **`1873 ms/bài`** | Chạy cục bộ `ONNX-CPU`, không cần GPU |
| Thời gian sinh nhận xét TB (`gemini`) | **`3180.7 ms/bài`** | Nhanh, không làm treo giao diện |
| Tỷ lệ hợp lệ cấu trúc JSON/Schema 4 mục | **`40/40` (100%)** | Đủ Tổng quan + Ngữ pháp + Từ vựng + Mạch lạc |
| Độ khớp khung mức điểm (`band_aligned_auto`) | **`37/40` (92%)** | Nhận xét nhất quán với điểm số DeBERTa-v3 |
| Tỷ lệ bao phủ đủ 3 tiêu chí thành phần | **`34/40` (85%)** | Đề cập đủ Grammar, Vocabulary, Coherence |
| Tỷ lệ trích dẫn câu gốc không bịa lỗi | **98.6% (145/147)** | Kiểm chứng `original_text in essay_text` |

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

- **Kết quả Live Gemini API (`gemini-3.5-flash-lite`):** Đã gọi trực tiếp thành công trên **`39/40`** bài luận thật; tỷ lệ trích dẫn nguyên văn chính xác (`original_text in essay_text`, không bịa lỗi) đạt **98.6% (145/147)**; cấu trúc JSON 4 mục hợp lệ **`40/40` (100.0%)**; sắc thái nhận xét khớp khung điểm DeBERTa-v3 đạt **`37/40` (92.5%)**.

## 3. Mẫu Minh họa Kết quả (Trích từ Bảng 40 Bài)

| Essay ID | Set | Điểm gốc | DeBERTa ONNX (0–10) | Nguồn nhận xét | Tóm tắt nhận xét sinh ra |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `620` | `ASAP_1` | `7/12` (`5.0`) | **`4.7`** (G:`5.2`, V:`4.7`, C:`4.9`) | `Gemini AI` | Bài luận ở mức trung bình, có ý tưởng cơ bản về cách máy tính ảnh hưởng tích cực đến cuộc sống nhưng bị lặp ý nhiều lần giữa các đoạ... |
| `824` | `ASAP_1` | `9/12` (`7.0`) | **`7.2`** (G:`4.3`, V:`4.6`, C:`5.4`) | `Local Fallback` | Bài luận đạt mức Khá – Tốt (7.2/10), nội dung khá thuyết phục và kiểm soát tốt các tiêu chí ngôn ngữ cơ bản. Độ dài hiện tại: 485 từ... |
| `6657` | `ASAP_3` | `3/3` (`10.0`) | **`9.1`** (G:`6.0`, V:`6.2`, C:`7.2`) | `Gemini AI` | Bài luận có nội dung bám sát đề bài, giải thích được ảnh hưởng của môi trường sa mạc đối với người đi xe đạp. Tuy nhiên, bài viết vẫ... |
| `12373` | `ASAP_5` | `4/4` (`10.0`) | **`8.7`** (G:`8.5`, V:`8.4`, C:`7.8`) | `Gemini AI` | Bài luận có bố cục rõ ràng, phân tích tốt về tâm trạng trong đoạn hồi ký với các chi tiết dẫn chứng xác thực. Điểm số tổng quan là 8... |
| `18943` | `ASAP_7` | `24/30` (`8.0`) | **`7.0`** (G:`9.0`, V:`8.7`, C:`9.0`) | `Gemini AI` | Bài luận có nội dung kể chuyện khá lôi cuốn về chủ đề sự kiên nhẫn, đạt điểm tổng quan 7.0/10. Mặc dù cấu trúc ngữ pháp và từ vựng c... |
| `21325` | `ASAP_8` | `45/60` (`7.5`) | **`8.4`** (G:`7.9`, V:`8.3`, C:`8.5`) | `Gemini AI` | Bài luận đạt điểm tổng quan 8.4/10 với cách kể chuyện hấp dẫn, miêu tả cảm xúc chi tiết và làm nổi bật vai trò giải tỏa căng thẳng c... |
