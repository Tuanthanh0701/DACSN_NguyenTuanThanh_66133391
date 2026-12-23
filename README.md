# Đồ Án Cơ Sở Ngành: Sửa lỗi chính tả tiếng Việt bằng khoảng cách chỉnh sửa

- **Sinh viên thực hiện:** Nguyễn Tuấn Thanh – MSSV: 66133391
- **Giảng viên hướng dẫn:** ThS. Ngô Nguyễn Tường Nghi
- **Ngôn ngữ & Môi trường:** Python 3 (Google Colab)

## 1. Cấu trúc thư mục

- `edit_distance.py`: Cài đặt lõi thuật toán Levenshtein chuẩn và Weighted Damerau-Levenshtein bằng Quy hoạch động (không dùng thư viện ngoài).
- `bk_tree.py`: Cài đặt cấu trúc chỉ mục BK-Tree và cắt tỉa theo bất đẳng thức tam giác.
- `ngram_ranker.py`: Mô hình ngôn ngữ Bigram làm mượt Laplace ($\alpha = 0{,}1$) và hàm xếp hạng ứng viên kết hợp khoảng cách chỉnh sửa với ngữ cảnh.
- `demo_spellcheck.py`: Mô-đun xử lý câu (`fix_sentence`) hỗ trợ chạy câu mẫu có sẵn và nhập câu sai trực tiếp từ bàn phím, in ra câu đã sửa cùng Top-3 ứng viên từng từ.
- `evaluate_spellcheck.py`: Kịch bản đánh giá hiệu năng BK-Tree và mô hình Bigram trên bộ 160 mẫu lỗi giả lập.
- `eval_week6_split.py`: Tách dữ liệu theo tỷ lệ 90/10 (`seed = 42`) và đánh giá độ chính xác Top-1 trên tập Test độc lập 10% (Bảng 5.1).
- `eval_week6_baseline_lambda.py`: Cải tiến Baseline (Edit + Unigram), chia dữ liệu 80/10/10, khảo sát $\lambda \in \{0; 0{,}25; 0{,}5; 0{,}75; 1\}$ trên tập Dev để chọn $\lambda^* = 0{,}75$ và đánh giá trên tập Test độc lập (Bảng 5.2 & Bảng 5.3).
- `test_edit_distance.py`: Bộ Unit Test kiểm chứng độ chính xác với các cặp từ tính tay.
- `test_bk_tree.py`: Bộ Unit Test kiểm chứng cấu trúc cây BK-Tree và kết quả truy vấn theo ngưỡng $k$.
- `test_ngram_ranker.py`: Bộ Unit Test kiểm chứng xác suất Bigram Laplace, thứ tự xếp hạng theo ngữ cảnh và ảnh hưởng của $\lambda$.
- `data/tudien_amtiet.txt`: Từ điển 15.716 âm tiết thuần Việt chuẩn hóa Unicode NFC.
- `data/corpus_vi_clean.txt`: Kho ngữ liệu Wikipedia tiếng Việt sạch (35.106 câu / 6,49 MB, chuẩn hóa NFC, đã lọc chữ Hán và các mục chú thích).
- `data/corpus_train_90.txt` & `data/corpus_test_10.txt`: Các tập ngữ liệu tách phục vụ đánh giá độc lập.

## 2. Hướng dẫn chạy kiểm thử (Unit Test)

```bash
python -m unittest -v test_edit_distance.py
python -m unittest -v test_bk_tree.py
python -m unittest -v test_ngram_ranker.py

# Thực nghiệm & tái tạo đánh giá BK-Tree và mô hình Bigram cơ bản (160 lỗi giả lập)
python evaluate_spellcheck.py

# Thực nghiệm & tái tạo Bảng 5.1: Tách dữ liệu 90/10 và đánh giá trên tập Test độc lập
python eval_week6_split.py

# Thực nghiệm & tái tạo Bảng 5.2 & Bảng 5.3: Baseline Unigram, khảo sát lambda trên Dev và đánh giá Test
python eval_week6_baseline_lambda.py

# Chạy demo sửa câu (câu mẫu có sẵn hoặc nhập từ bàn phím qua input())
python demo_spellcheck.py
```

## 3. Tóm tắt kết quả thực nghiệm

- **Dữ liệu chuẩn hóa:** 15.716 âm tiết thuần Việt chuẩn Unicode NFC và 35.106 câu (~6,49 MB) trích từ Wikipedia tiếng Việt.
- **Hiệu năng BK-Tree:** Cắt giảm **88,0% – 99,4%** số lần gọi hàm tính khoảng cách chỉnh sửa so với duyệt vét cạn toàn bộ từ điển (với ngưỡng bán kính $k \le 2$).
- **Độ chính xác Top-1 (tập Test độc lập 80/10/10, $\lambda^* = 0{,}75$):** Mô hình kết hợp Edit + Bigram đạt **89,4% (143/160)**, cao hơn **30,6 điểm phần trăm** so với Baseline cải tiến Edit + Unigram (**58,8%**).