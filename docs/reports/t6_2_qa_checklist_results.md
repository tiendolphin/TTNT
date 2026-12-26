# Biên bản Kiểm thử Nghiệm thu Ứng dụng Desktop (`QA-01` → `QA-08` — `T6.2`)

> **Ngày kiểm thử:** 2026-12-26  
> **Phiên bản ứng dụng:** `main.py` (`ttkbootstrap`, chủ đề `flatly`, Python `3.14.0`, Windows)  
> **Mô hình triển khai thực tế:** `models/deberta_aes_onnx/model_quantized.onnx` (**Weight-Only INT8 + FP16 Embeddings**, `328.84 MB`, thiết bị `ONNX-CPU`, không nạp `torch` khi khởi chạy)  
> **Bộ dữ liệu kiểm thử:** 15 tệp mẫu trong [demo_samples/](../../demo_samples/README.md) (`demo_manifest.csv`)  
> **Trạng thái `.env` lúc kiểm thử:** Không có `GEMINI_API_KEY` (xác thực thực tế toàn bộ luồng Offline / `Local Fallback`, cộng kiểm chứng tích hợp luồng Gemini UI & lưu CSV bằng bộ giả lập kiểm soát có schema chuẩn).

---

## 1. Bảng Tổng hợp Kết quả QA-01 → QA-08

| Mã QA | Kịch bản kiểm thử | Kết quả thực tế đo được | Trạng thái | Bằng chứng trực quan |
| :---: | :--- | :--- | :---: | :--- |
| **QA-01** | Khởi động ứng dụng (`python main.py`), nạp mô hình trên luồng nền | Dựng cửa sổ chính **`0.727s`** (`< 1.0s` ✅; tổng cold process `1.109s`), **không import `torch`/`transformers`** khi bật app; thanh trạng thái tự chuyển từ `⏳ Đang nạp mô hình AI...` sang `✅ Sẵn sàng (ONNX-CPU)` sau **`6.55s`**. | ✅ **PASS** | [Tab 1](../figures/gui/gui_tab1_single_scoring.png) |
| **QA-02** | Chấm bài đơn lẻ — Văn bản + Đề `ASAP_1` | Nạp `02_set1_good_computers.txt` (503 từ, nhãn thật `12/12`): trả về **Tổng `9.3/10`**, Ngữ pháp `9.1`, Từ vựng `9.0`, Mạch lạc `8.9`, quy đổi **`ASAP: 11/12 (2 - 12)`** trong **`1134 ms`** (`ONNX-CPU`); nhúng biểu đồ `TraitScoreChart` đủ 6 thanh không chồng chữ; nhận xét `Local Fallback` đầy đủ *(ghi chú: kiểm thử gọi Gemini thật chờ nạp `GEMINI_API_KEY` trong Tab 4)*. | ✅ **PASS** *(Offline thật; live Gemini chờ API key)* | [Tab 1](../figures/gui/gui_tab1_single_scoring.png) |
| **QA-03** | Chấm bài đơn lẻ — Đề tự do + File `.docx` và `.pdf` | Chọn `Đề bài tự do (Cross-prompt)`: `11_free_prompt_ai_education_strong.docx` đạt **`8.4/10`** (`398 ms`); `12_free_prompt_social_media_weak.pdf` đạt **`4.8/10`** (`221 ms`). Cột `Diem_ASAP_Goc` ghi chính xác `"-"` trong CSV. | ✅ **PASS** | — |
| **QA-04** | Chấm hàng loạt hỗn hợp 15 tệp (`.txt`/`.docx`/`.pdf` + 3 tệp lỗi) | Nạp đủ 15 tệp từ `demo_samples/`, mặc định tắt Gemini; hoàn tất toàn lô trong **`9.88s`** trên luồng nền không đơ UI: **`12` thành công** (Điểm TB `6.41`, Cao nhất `9.3`, Thấp nhất `1.0`), **`3` tệp lỗi** được báo chính xác từng nguyên nhân bằng tiếng Việt và tô đỏ nhạt mà không ngắt lô. | ✅ **PASS** | [Tab 2](../figures/gui/gui_tab2_batch_scoring.png) |
| **QA-05** | Chế độ Offline / Không `GEMINI_API_KEY` | Không cấu hình `.env` (`has_api_key = False`): toàn bộ **`15/15`** bài đơn & lô chấm chuẩn 4 điểm cục bộ `DeBERTa-v3` ONNX INT8 và tự động gắn nguồn `Local Fallback`, **0 crash**. | ✅ **PASS** | [Tab 1](../figures/gui/gui_tab1_single_scoring.png), [Tab 2](../figures/gui/gui_tab2_batch_scoring.png) |
| **QA-06** | Cửa sổ chi tiết (`DetailWindow`) & cập nhật giải thích Gemini | Mở `DetailWindow` cho bài `02_set1_good_computers.txt`: hiển thị đủ toàn văn, 4 điểm, biểu đồ 3 tiêu chí, nhận xét và bảng gợi ý sửa. Bấm *"✨ Tạo / Cập nhật giải thích Gemini"* khi thiếu key hiện cảnh báo thân thiện không crash; xác thực luồng lưu `db.update_feedback()` cập nhật lại `ketqua_chamdiem.csv` và `Treeview` lịch sử sang `Gemini AI` *(cần chạy thêm 1 lượt live khi nhập `GEMINI_API_KEY` thật)*. | ✅ **PASS** *(UI + CSV xác thực; live Gemini chờ API key)* | [DetailWindow](../figures/gui/gui_detail_window.png) |
| **QA-07** | Tab Lịch sử & Xuất CSV báo cáo chuẩn Excel tiếng Việt | Xuất file báo cáo CSV từ Tab 3: xác nhận chữ ký BOM **`EF BB BF` (`utf-8-sig`)**, bọc **`csv.QUOTE_ALL`**, đúng **14 cột sạch** (loại bỏ `Chi_Tiet_JSON` & `Noi_Dung_Bai_Luan`), đủ `15` dòng không lệch cột, giữ nguyên dấu tiếng Việt. | ✅ **PASS** | [Tab 3](../figures/gui/gui_tab3_history.png) |
| **QA-08** | Xử lý khóa file Excel (`PermissionError`) & Tab Cài đặt | Mô phỏng `ketqua_chamdiem.csv` bị Excel khóa ghi (`PermissionError`): ứng dụng hiện hộp thoại cảnh báo thân thiện `"Chưa lưu được kết quả"`, **giữ nguyên điểm trên màn hình** và bật nút *"💾 Lưu lại kết quả vào CSV"*; sau khi bỏ khóa bấm nút lưu lại thành công 100%. Kiểm tra Tab 4 hiển thị chuẩn đường dẫn mô hình & thiết lập `.env`. | ✅ **PASS** | [Tab 4](../figures/gui/gui_tab4_settings.png) |

---

## 2. Lỗi UI Phát hiện & Đã Khắc phục trong Quá trình QA

- **Phát hiện (QA-07 — Tab 3 Lịch sử trên Windows DPI scaling):** Tiêu đề cột `Thời gian`, `Tổng điểm`, `Ngữ pháp`, `ASAP gốc` và `Nguồn nhận xét` trong bảng `tree_history` hơi chật làm cắt ký tự cuối.
- **Khắc phục:** Đã nới độ rộng chuẩn các cột cố định trong [main.py](../../main.py) (`thoi_gian: 156px`, `tong_diem: 92px`, `ngu_phap: 88px`, `asap_goc: 88px`, `nguon: 134px`) và xác nhận ảnh chụp lại [gui_tab3_history.png](../figures/gui/gui_tab3_history.png) hiển thị đầy đủ, không cắt chữ.

---

## 3. Chi tiết 3 Tệp Ngoại lệ Được Bắt Chuẩn ở QA-04

| STT | Tên tệp trong `demo_samples/` | Loại lỗi cố ý | Thông báo hiển thị trên `Treeview` Tab 2 |
| :---: | :--- | :--- | :--- |
| 13 | `13_scanned_image_only.pdf` | PDF chỉ chứa ảnh quét (`0` ký tự text layer, `40 KB`) | `❌ File PDF không có lớp văn bản (ảnh quét chưa hỗ trợ OCR).` |
| 14 | `14_empty_sample.txt` | Tệp văn bản rỗng `0 byte` | `❌ Tệp bài luận '14_empty_sample.txt' bị rỗng (0 byte).` |
| 15 | `15_unsupported_format.png` | Tệp ảnh `.png` ngoài danh sách hỗ trợ | `❌ Định dạng tệp '.png' không được hỗ trợ. Chỉ chấp nhận: .txt, .docx, .pdf.` |

---

## 4. Lưu ý Xác nhận Live Gemini trước Giờ Bảo vệ

Vì máy kiểm thử hiện chưa khai báo `GEMINI_API_KEY` trong `.env`, các đường dẫn gọi API thật ở **QA-02** và **QA-06** cần được kiểm tra nhanh (~30 giây) ngay sau khi nhập khóa API vào **Tab 4 — Cài đặt & Hệ thống**:
1. Mở Tab 4 → nhập `GEMINI_API_KEY` → bấm **"Lưu cài đặt (.env)"** → bấm **"Kiểm tra kết nối Gemini"** (kỳ vọng `✅ Kết nối thành công`).
2. Quay lại Tab 1 → bật công tắc *"Sinh giải thích chi tiết (Gemini AI)"* → chấm thử `01_set1_weak_computers.txt` để quan sát bảng gợi ý sửa lỗi nguyên văn tiếng Anh.
3. Hoặc chạy nhanh dòng lệnh đánh giá 40 bài `T6.3` với cờ `--mode gemini` (xem [t6_3_feedback_eval_summary.md](./t6_3_feedback_eval_summary.md)).
