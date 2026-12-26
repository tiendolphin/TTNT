# Báo cáo Phân tích Lỗi (Error Analysis — `T3.4`)

> **Mô hình phân tích:** `microsoft/deberta-v3-base` Multi-Task (5-Fold Stratified CV OOF trên toàn bộ **12.978** bài luận ASAP + ASAP++, `max_length = 768`, Sliding Window căn lề phải `768/384`).  
> **Bảng chi tiết Top-20 bài sai số lớn nhất:** [t3_4_error_analysis.csv](./t3_4_error_analysis.csv)

---

## 1. Phân bố Sai số Toàn cục (12.978 bài luận)

- **Mean QWK (8 bộ đề):** `0.7962` (`0.7959 ± 0.0056` qua 5 fold)
- **Overall MAE (thang 0–10):** `0.9222` | **Trung vị sai số (Median AE):** `0.7266` | **RMSE (0–10):** `1.2261`
- **Độ lệch có dấu trung bình ($\hat{y} - y$):** `+0.0499` *(gần như không thiên lệch hệ thống)*
- **Phân vị sai số lớn:** `P95 = 2.3968`, `P99 = 3.5938`
  - Bài có $|\text{err}| \ge 2.0$: `1.146 / 12.978` (`8.83%`)
  - Bài có $|\text{err}| \ge 3.0$: `264 / 12.978` (`2.03%`)
  - Bài có $|\text{err}| \ge 4.0$: `102 / 12.978` (`0.79%`)

### Phân bố sai số theo từng bộ đề ASAP

| Bộ đề | Thể loại | Số bài | MAE (0–10) | RMSE (0–10) | Bias ($\hat{y}-y$) | QWK | Số bài $|\text{err}| \ge 3.0$ | Tỷ lệ $\ge 3.0$ | Độ dài TB (từ) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ASAP_1** | Persuasive | 1.783 | `0.632` | `0.797` | `+0.010` | `0.8420` | 3 | `0.17%` | 368.1 |
| **ASAP_2** | Persuasive | 1.800 | `0.787` | `0.985` | `+0.077` | `0.7141` | 8 | `0.44%` | 382.3 |
| **ASAP_3** | Source-Dependent | 1.726 | `1.348` | `1.796` | `-0.005` | `0.7111` | **127** | **`7.36%`** | 108.8 |
| **ASAP_4** | Source-Dependent | 1.772 | `1.231` | `1.577` | `+0.072` | `0.8330` | **72** | **`4.06%`** | 94.5 |
| **ASAP_5** | Source-Dependent | 1.805 | `0.980` | `1.219` | `-0.020` | `0.8252` | 30 | `1.66%` | 122.7 |
| **ASAP_6** | Source-Dependent | 1.800 | `0.995` | `1.214` | `+0.139` | `0.8225` | 22 | `1.22%` | 154.1 |
| **ASAP_7** | Narrative | 1.569 | `0.631` | `0.802` | `+0.041` | `0.8492` | 1 | `0.06%` | 168.8 |
| **ASAP_8** | Narrative | 723 | **`0.507`** | **`0.658`** | `+0.131` | `0.7721` | 1 | `0.14%` | 609.7 |

**Nhận xét nổi bật:**
- Trên 4 bộ đề **viết luận dài tự do** (`ASAP_1`, `ASAP_2`, `ASAP_7`, `ASAP_8`), mô hình đạt độ chính xác rất cao (**MAE chỉ `0.51 – 0.79` điểm/10**, chỉ `13 / 5.875` bài = `0.22%` lệch $\ge 3.0$ điểm). Nhờ `max_length = 768` + Sliding Window căn lề phải `768/384`, `ASAP_8` (trung bình 610 từ) có **MAE thấp nhất toàn bộ 8 bộ đề (`0.507`)**.
- Ngược lại, **100% Top-20 sai số lớn nhất** và **`75.4%` (`199/264`) số bài lệch $\ge 3.0$ điểm** tập trung ở **ASAP_3 và ASAP_4** (thang điểm nguyên rời rạc chỉ 4 bậc `0–3`, nơi mỗi bậc tương ứng `3.33` điểm trên thang `0–10`).

---

## 2. Phân loại Nguyên nhân Gốc rễ trên Top-20 Bài Sai số Lớn nhất

| Nhóm nguyên nhân (`root_cause_category`) | Số lượng | Tỷ lệ | Hướng sai số chủ yếu | Ví dụ điển hình (`essay_id`) |
| :--- | :---: | :---: | :--- | :--- |
| **`Nhieu_nhan_du_lieu`** *(Nhiễu nhãn trong tập Kaggle ASAP)* | **8** | **40%** | 6 thấp / 2 cao | `9870` (5 từ `"Reserved need to check keenly"` nhưng nhãn `3/3`), `10288` & `10083` (181–183 từ phân tích sắc sảo nhưng nhãn `0/3`), `7633`, `10057`, `6332`, `7673`, `7577` |
| **`Thang_diem_roi_rac_va_cham_gat`** *(Thang 0–3 thô & giám khảo tổng chấm gắt hơn nhãn ASAP++)* | **6** | **30%** | 6 máy chấm cao | `6549`, `6204`, `9755`, `10045`, `7619`, `6974` — 4/6 bài được chính giám khảo ASAP++ chấm 3 tiêu chí thành phần đều `6.7/10`, nhưng điểm tổng gốc chỉ `1/3` (`3.33/10`) |
| **`Bai_ngan_dung_y_thieu_do_dai`** *(Bài ngắn 25–55 từ đúng từ khóa nên giám khảo cho tối đa)* | **3** | **15%** | 3 máy chấm thấp | `8931` (55 từ), `7161` (25 từ), `6799` (51 từ bị cắt cụt) — mô hình thiên lệch độ dài nên chấm `1/3` |
| **`Lac_huong_noi_dung_nguon`** *(Hiểu sai ngữ nghĩa bài đọc nguồn nhưng viết dài, trôi chảy)* | **2** | **10%** | 2 máy chấm cao | `9293` (163 từ, hiểu sai đoạn kết thành "yêu thiên nhiên"), `9652` (172 từ, hiểu nhầm "take that test again") |
| **`Thien_lech_do_dai_va_trich_dan`** *(Kể lại/chép nhiều trích dẫn kèm nhiều lỗi chính tả)* | **1** | **5%** | 1 máy chấm cao | `6200` (174 từ, kể cốt truyện nhiều lỗi chính tả, nhãn `0/3`, máy chấm `2/3`) |

---

## 3. Phân tích Bổ sung trên các Bộ đề Viết luận Dài (`ASAP_1`, `ASAP_2`, `ASAP_7`, `ASAP_8`)

Khảo sát riêng các bài lệch lớn nhất trong nhóm Persuasive / Narrative cho thấy 3 hạn chế thực sự của mô hình cần ghi nhận cho hướng phát triển tương lai:
1. **Nhạy cảm với bài lạc đề nhưng viết dài và trôi chảy (Off-topic / Wrong-genre):**
   - `ID=3379` (`ASAP_2`, 405 từ, nhãn `1/6 = 0.0` vs máy `5.31`): Đề hỏi về *kiểm duyệt sách ở thư viện*, nhưng học sinh viết 405 từ phàn nàn về việc *không trả sách đúng hạn*.
   - `ID=21315` (`ASAP_8`, 538 từ, nhãn `35/60 = 5.83` vs máy `9.22`): Đề yêu cầu *kể chuyện thật (Narrative)* về tiếng cười, nhưng học sinh viết bài nghị luận học thuật (*Expository*) nên từ vựng tốt đánh lừa mô hình.
2. **Thiên lệch độ dài (Length Bias) trên bài lan man > 600 từ:**
   - `ID=3316` (617 từ) và `ID=3249` (655 từ) ở `ASAP_2` có điểm gốc `3/6` (`4.0/10`) do diễn đạt rườm rà và sai ngữ pháp, nhưng mô hình chấm `7.27` và `7.23/10`.
3. **Nhiễu nhãn ở bài quá ngắn:**
   - `ID=19472` (`ASAP_7`, chỉ 23 từ nhưng nhãn gốc tới `19/30 = 6.33/10`; máy chấm `2.27/10`).

---

## 4. Hàm ý Thiết kế & Khuyến nghị cho Hệ thống Ứng dụng

1. **Khẳng định chất lượng DeBERTa-v3:** Khoảng **40%–70%** các ca sai số cực đại trong Top-20 xuất phát từ nhiễu nhãn gốc Kaggle ASAP (VD: `ID=9870`, `10288`, `10083`) hoặc bước nhảy thô `3.33 điểm/bậc` của thang `0–3` (nơi nhãn thành phần ASAP++ cũng đồng thuận với hướng chấm của mô hình).
2. **Vai trò bổ trợ của tầng Gemini AI (Hybrid Architecture):** Với các bài lạc đề (`ID=3379`) hoặc sai thể loại (`ID=21315`), tầng giải thích **Gemini AI** có thể đọc trực tiếp đề bài và chỉ rõ cho giáo viên biết học sinh viết lệch hướng — bù đắp đúng điểm yếu cố hữu của các bộ hồi quy Transformer.
3. **Hướng cải tiến tương lai:** Với bài đọc hiểu phụ thuộc nguồn (`Source-Dependent`), đưa thêm đoạn văn bản nguồn (*source passage*) vào đầu vào Cross-Prompt và áp dụng huấn luyện đối kháng với mẫu lạc đề (*adversarial off-topic sampling*) sẽ giúp giảm sai số nhóm `Lac_huong_noi_dung_nguon`.
