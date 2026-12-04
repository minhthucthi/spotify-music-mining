# Danh sách công việc triển khai dự án (TASKS)

Tệp này ghi chi tiết các công việc sẽ hiện thực theo trình tự chuẩn của một dự án khai phá dữ liệu hoàn chỉnh (CRISP-DM), từ khởi tạo hạ tầng đến điều phối pipeline đầu cuối.

**Tiến độ hiện tại:** Hoàn thành 10/10 task cốt lõi và Task 11 (nâng cấp chất lượng học thuật, hiệu chuẩn mô hình, Dashboard, notebook & kiểm thử).

---

## Task 1: Khởi tạo dự án và cấu trúc nền tảng

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Thiết lập kiến trúc thư mục, cấu hình trung tâm, hệ thống ghi log, kiểm thử nền tảng và khởi tạo kho lưu trữ Git.
- **Công việc chi tiết:**
  - [x] Khởi tạo cấu trúc thư mục (`config/`, `data/`, `notebooks/`, `outputs/`, `src/`, `tests/`).
  - [x] Tạo `.gitignore`, `.env.example`, `requirements.txt`, `pyproject.toml`.
  - [x] Xây dựng cấu hình trung tâm tại `config/config.yaml` (tham số dữ liệu, danh sách 11 audio features, cấu hình phân loại, phân cụm, luật kết hợp).
  - [x] Cài đặt module đọc cấu hình và chuẩn hóa đường dẫn (`src/config.py`).
  - [x] Cài đặt hệ thống logging thống nhất (`src/utils/logger.py`).
  - [x] Viết kiểm thử nền tảng (`tests/test_setup.py`) và tài liệu dự án (`README.md`).
- **Tệp liên quan:**
  - `config/config.yaml`
  - `src/__init__.py`, `src/config.py`, `src/utils/logger.py`
  - `tests/test_setup.py`
  - `.gitignore`, `.env.example`, `pyproject.toml`, `requirements.txt`, `README.md`
- **Tiêu chí hoàn thành:** `python -m pytest -v` chạy đạt toàn bộ kiểm thử khởi tạo; repository Git được khởi tạo trên nhánh `main`.
- **Commit đã thực hiện:**
  - `bdc1900 chore: initialize project structure and configuration`
  - `120d453 docs: rewrite README as standalone project overview`

---

## Task 2: Thu thập dữ liệu và kiểm tra schema

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Tải dữ liệu từ nguồn Kaggle thống nhất hoặc nạp CSV cục bộ, chuẩn hóa tên cột và kiểm tra tính hợp lệ của schema trước khi đưa vào xử lý.
- **Công việc chi tiết:**
  - [x] Bổ sung mục `validation` (`required_metadata_columns`, `column_ranges`) và tên tệp đầu vào/báo cáo vào `config/config.yaml`.
  - [x] Cài đặt chuẩn hóa tên cột (`normalize_raw_columns`), tải dữ liệu qua `kagglehub` (`download_kaggle_dataset`) và luồng nạp dữ liệu (`ingest_raw_data`) tại `src/data/ingest.py`.
  - [x] Cài đặt kiểm tra schema, đếm giá trị thiếu, đếm bản ghi/ID trùng lặp và phát hiện giá trị ngoài miền cho phép (`validate_raw_dataset`, `save_validation_report`) tại `src/data/validate.py`.
  - [x] Bổ sung giao diện dòng lệnh `python -m src.data.ingest` hỗ trợ `--input-csv`, `--force-download`, `--no-report`.
  - [x] Viết bộ unit test kiểm tra đầy đủ các trường hợp nạp và kiểm định schema (`tests/test_data_ingestion.py`).
- **Tệp liên quan:**
  - `config/config.yaml`
  - `src/data/__init__.py`, `src/data/ingest.py`, `src/data/validate.py`
  - `tests/test_data_ingestion.py`
- **Tiêu chí hoàn thành:** `python -m pytest -v` đạt 11/11 kiểm thử; `python -m src.data.ingest --help` hoạt động sạch không cảnh báo; xuất được `outputs/reports/raw_data_validation_report.json` khi có dữ liệu thô.
- **Commit đã thực hiện:**
  - `d677aec feat(data): implement data ingestion and schema validation`

---

## Task 3: Làm sạch dữ liệu và kiểm tra toàn vẹn

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Tạo tập dữ liệu sạch, nhất quán về kiểu dữ liệu và miền giá trị, loại bỏ dữ liệu lỗi mà không làm sai lệch phân phối tự nhiên của audio features.
- **Công việc chi tiết:**
  - [x] Loại bỏ bản ghi trùng lặp theo `track_id` (ưu tiên giữ bản ghi có `popularity` cao hơn hoặc thông tin đầy đủ hơn) và loại bỏ bản ghi trùng hoàn toàn.
  - [x] Loại bỏ các dòng thiếu 11 audio features hoặc thiếu các cột định danh cốt lõi (`track_id`, `track_name`, `artists`, `track_genre`, `popularity`).
  - [x] Chuẩn hóa kiểu dữ liệu (ép kiểu `explicit` về boolean/int, chuẩn hóa chuỗi thể loại về dạng viết thường và bỏ khoảng trắng thừa, tính thêm `duration_min` từ `duration_ms`).
  - [x] Lọc các bản ghi vi phạm miền giá trị nghiệp vụ theo `validation.column_ranges` trong `config/config.yaml`.
  - [x] Xử lý ngoại lệ có chọn lọc: áp dụng giới hạn IQR cho `loudness` và `tempo`, đồng thời giữ nguyên không cắt IQR đối với các cột trong `skewed_features_no_iqr_clip` (`instrumentalness`, `speechiness`, `liveness`).
  - [x] Lưu dữ liệu đã làm sạch vào `data/interim/spotify_cleaned.csv` và báo cáo thống kê số dòng trước/sau làm sạch vào `outputs/reports/cleaning_report.json`.
  - [x] Viết unit test kiểm tra loại trùng lặp, giữ nguyên cột lệch phân phối và kiểm chứng đầu ra sạch hoàn toàn (0 NaN).
- **Tệp liên quan:**
  - `src/data/clean.py`
  - `tests/test_data_cleaning.py`
  - `data/interim/spotify_cleaned.csv` (output)
  - `outputs/reports/cleaning_report.json` (output)
- **Tiêu chí hoàn thành:** Tập `spotify_cleaned.csv` không còn giá trị NaN ở các cột bắt buộc, không còn trùng `track_id`, mọi giá trị nằm trong miền hợp lệ và toàn bộ unit test đạt 100%.
- **Commit đã thực hiện:**
  - `996b24e feat(cleaning): implement data cleaning and integrity checks`

---

## Task 4: Phân tích khám phá dữ liệu (EDA)

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Hiểu sâu phân phối từng đặc trưng âm học, mối tương quan giữa các biến, ảnh hưởng của nhóm `popularity == 0` và sự khác biệt giữa nhóm bài hát Hit với Not Hit theo thể loại.
- **Công việc chi tiết:**
  - [x] Tính bảng thống kê mô tả (mean, median, std, min, max, skewness, kurtosis, phân vị) cho 11 audio features, `popularity`, `duration_ms` và `duration_min`.
  - [x] Vẽ biểu đồ phân phối đơn biến (histogram kết hợp KDE) cho các audio features, `duration_min` và `popularity` (kèm phân tích nhóm `popularity == 0`).
  - [x] Tính và vẽ heatmap ma trận tương quan đa biến (Pearson và Spearman) giữa các audio features, `duration_min` và `popularity`.
  - [x] Phân tích phân bố theo `track_genre` và `explicit`: Top thể loại có số lượng bài nhiều nhất và Top thể loại có tỷ lệ Hit (`popularity >= 60`, đối chiếu thêm ngưỡng `>= 70`) cao nhất.
  - [x] So sánh phân phối audio features giữa hai nhóm Hit và Not Hit kèm kiểm định phi tham số Mann-Whitney U và hệ số ảnh hưởng `rank_biserial_corr`.
  - [x] Đóng gói hàm phân tích tự động tại `src/eda/analyze.py`, xuất `outputs/reports/eda_summary.json` và 5 biểu đồ PNG vào `outputs/figures/`, đồng thời xây dựng notebook `notebooks/01_eda.ipynb`.
  - [x] Viết unit test kiểm tra các hàm tổng hợp thống kê, kiểm định và xuất file báo cáo/biểu đồ EDA (`tests/test_eda.py`).
- **Tệp liên quan:**
  - `src/eda/__init__.py`, `src/eda/analyze.py`
  - `notebooks/01_eda.ipynb`
  - `tests/test_eda.py`
  - `outputs/reports/eda_summary.json` (output)
  - `outputs/figures/` (output)
- **Tiêu chí hoàn thành:** Sinh đầy đủ các biểu đồ EDA rõ nét và tệp tóm tắt `eda_summary.json`; kiểm thử EDA chạy đạt.
- **Commit đã thực hiện:**
  - `8c52ee4 feat(eda): add statistical summaries and EDA visualizations`

---

## Task 5: Kỹ thuật đặc trưng và tách tập Train/Test

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Tạo biến mục tiêu, trích xuất đặc trưng miền bài hát không rò rỉ, tách tập dữ liệu hợp lý và xây dựng bộ tiền xử lý không rò rỉ dữ liệu (`No Data Leakage`).
- **Công việc chi tiết:**
  - [x] Tạo biến mục tiêu nhị phân `is_hit` từ `popularity >= 60` (ngưỡng lấy từ `classification.hit_popularity_threshold`).
  - [x] Tạo thêm các đặc trưng miền bài hát không rò rỉ: `artist_count`, `is_collab`, `energy_danceability`, `mood_intensity`, `is_instrumental`.
  - [x] Loại bỏ các cột gây rò rỉ đáp án (`popularity`, `track_id`, `track_name`, `artists`, `album_name`, `duration_ms`, `is_hit`, `split`) khỏi ma trận đặc trưng `X`.
  - [x] Thực hiện tách tập Train/Test theo tỷ lệ `80/20` với `stratify=is_hit` và `random_state=42`, đồng thời thống kê tỷ lệ trùng nghệ sĩ chính vào báo cáo.
  - [x] Xây dựng `build_preprocessor()` chưa fit dùng `sklearn.compose.ColumnTransformer` (`StandardScaler` cho đặc trưng số, `passthrough` cho đặc trưng nhị phân, `OneHotEncoder(handle_unknown="ignore")` cho `key`, `time_signature` và toàn bộ 113 thể loại `track_genre`).
  - [x] Lưu bảng dữ liệu chưa scale/chưa one-hot kèm cột `split` tại `data/processed/spotify_featured.csv`, xuất `outputs/reports/feature_engineering_report.json` và viết unit test kiểm tra không rò rỉ dữ liệu.
- **Tệp liên quan:**
  - `src/features/__init__.py`, `src/features/build_features.py`
  - `tests/test_features.py`
  - `data/processed/spotify_featured.csv` (output)
  - `outputs/reports/feature_engineering_report.json` (output)
- **Tiêu chí hoàn thành:** `ColumnTransformer` chỉ được `fit` trên tập Train, toàn bộ đặc trưng và thể loại được mã hóa sạch (0 NaN sau transform), tỷ lệ Hit giữa Train và Test cân bằng, unit test đạt 100%.
- **Commit đã thực hiện:**
  - `0044deb feat(features): add feature engineering and preprocessing pipeline`

---

## Task 6: Huấn luyện và đánh giá mô hình Phân loại (Classification)

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Huấn luyện, kiểm chứng chéo và so sánh nhiều thuật toán phân loại bài hát Hit/Not Hit nhằm chọn ra mô hình có hiệu năng tổng quát tốt nhất.
- **Công việc chi tiết:**
  - [x] Xây dựng `sklearn.pipeline.Pipeline` gắn liền bước tiền xử lý từ Task 5 với từng mô hình để đảm bảo an toàn trong Cross-Validation.
  - [x] Huấn luyện và so sánh 4 mô hình: Logistic Regression (baseline), Decision Tree, Random Forest và HistGradientBoostingClassifier (cân bằng lớp bằng `class_weight="balanced"`).
  - [x] Đánh giá trên tập Train bằng Stratified 5-Fold Cross-Validation (`pr_auc`, `roc_auc`, `f1`, `precision`, `recall`, `accuracy`), chọn mô hình tốt nhất theo `PR-AUC` và tinh chỉnh ngưỡng trên xác suất Out-of-Fold.
  - [x] Đánh giá mô hình tốt nhất và các mô hình đối chứng trên tập Test độc lập: Classification Report, ROC-AUC, PR-AUC, Confusion Matrix (tại ngưỡng `0.50` và ngưỡng tối ưu OOF) và đường cong ROC/PR.
  - [x] Tính Permutation Feature Importance (độ giảm PR-AUC trên 20 cột gốc) kết hợp trích xuất Top đặc trưng one-hot nếu mô hình hỗ trợ.
  - [x] Lưu mô hình tốt nhất (`outputs/models/hit_classifier.joblib`), bảng so sánh metrics (`outputs/reports/classification_metrics.json`) và tệp dự đoán trung thực (OOF cho Train, Hold-out cho Test) tại `data/processed/spotify_classification_predictions.csv`.
  - [x] Viết unit test kiểm tra luồng train, lưu/tải model `.joblib`, nguồn dự đoán và cấu trúc file metrics (`tests/test_classification.py`).
- **Tệp liên quan:**
  - `src/models/__init__.py`, `src/models/train_classification.py`, `src/models/evaluate_classification.py`
  - `tests/test_classification.py`
  - `outputs/models/hit_classifier.joblib` (output)
  - `outputs/reports/classification_metrics.json` (output)
  - `data/processed/spotify_classification_predictions.csv` (output)
- **Tiêu chí hoàn thành:** Có bảng so sánh khách quan giữa các mô hình qua CV và Test set, biểu đồ đánh giá được lưu vào `outputs/figures/`, dự đoán tập Test tách biệt rõ khỏi tập Train.
- **Commit đã thực hiện:**
  - `c181ee0 feat(classification): implement multi-model training and evaluation`

---

## Task 7: Phân cụm bài hát (Clustering)

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Khám phá các nhóm phong cách âm nhạc tự nhiên dựa trên đặc trưng âm học và đối chiếu giữa nhiều thuật toán phân cụm.
- **Công việc chi tiết:**
  - [x] Chuẩn hóa 9 đặc trưng âm học liên tục bằng `StandardScaler` (loại bỏ `key` và `mode` rời rạc để tối ưu khoảng cách Euclidean).
  - [x] Chạy K-Means trong khoảng `k_min=2` đến `k_max=10`, ghi nhận và vẽ biểu đồ Elbow (Inertia), Silhouette Score, Calinski-Harabasz Index và Davies-Bouldin Index; chọn `K` tối ưu trong dải giàu ngữ nghĩa `4..6` đồng thời ghi nhận đỉnh Silhouette toàn cục.
  - [x] Đối chứng K-Means với Agglomerative Clustering (Ward) và Gaussian Mixture Model (GMM) trên tập mẫu phân tầng 10,000 bài (so sánh Silhouette, Calinski-Harabasz, Davies-Bouldin và Adjusted Rand Index).
  - [x] Tự động gán nhãn mô tả cụm theo z-score đặc trưng và lập hồ sơ từng cụm (`cluster_profiles.csv`): giá trị trung bình 9 audio features, số lượng bài, tỷ lệ Hit trong từng cụm và Top 5 thể loại đặc trưng.
  - [x] Trực quan hóa phân cụm bằng 3 biểu đồ (`clustering_k_selection.png`, `clustering_pca_2d.png`, `clustering_radar_charts.png`) vào `outputs/figures/`.
  - [x] Lưu model Pipeline tại `outputs/models/cluster_model.joblib`, xuất `data/processed/spotify_with_clusters.csv`, `outputs/reports/clustering_metrics.json` và viết unit test (`tests/test_clustering.py`).
- **Tệp liên quan:**
  - `src/models/clustering.py`
  - `tests/test_clustering.py`
  - `outputs/models/cluster_model.joblib` (output)
  - `data/processed/spotify_with_clusters.csv` (output)
  - `outputs/reports/cluster_profiles.csv`, `outputs/reports/clustering_metrics.json` (output)
  - `outputs/figures/` (output)
- **Tiêu chí hoàn thành:** Lựa chọn K có cơ sở định lượng từ nhiều chỉ số đánh giá, bảng hồ sơ cụm giải thích được đặc trưng từng nhóm nhạc, unit test đạt 100%.
- **Commit đã thực hiện:**
  - `5c327c1 feat(clustering): implement K-Means clustering and cluster profiling`

---

## Task 8: Khai phá luật kết hợp (Association Rules)

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Phát hiện các quy luật đồng xuất hiện có ý nghĩa giữa các đặc trưng âm học, cụm nhạc và trạng thái Hit bằng thuật toán FP-Growth.
- **Công việc chi tiết:**
  - [x] Rời rạc hóa kết hợp (Hybrid): 3 phân vị Low/Medium/High cho 6 biến liên tục (`danceability`, `energy`, `loudness`, `acousticness`, `valence`, `tempo`) và ngưỡng nghiệp vụ Spotify cho 3 biến lệch mạnh (`instrumentalness`, `speechiness`, `liveness`).
  - [x] Bổ sung các hạng mục ngữ cảnh (`cluster`, `explicit`, `is_collab`, `is_hit=Hit`) vào ma trận giao dịch boolean (`encode_transactions`).
  - [x] Chạy thuật toán FP-Growth (`mlxtend.frequent_patterns.fpgrowth`) cho hai nhánh: luật tổng quát (`min_support=0.05`, `min_confidence=0.40`, `min_lift=1.2`, `max_len=4`) và luật hướng tới Hit (`min_support=0.015`, `min_confidence=0.15`, `min_lift=1.3`, `max_len=4`).
  - [x] Lọc vế phải đơn gọn (1 mục ở vế phải) và sắp xếp theo Lift/Confidence/Support để loại bỏ luật trùng lặp khó diễn giải.
  - [x] Tách rõ hai nhóm kết quả: luật tổng quát (`association_rules.csv`) và luật dẫn tới `is_hit=Hit` (`hit_association_rules.csv`), đồng thời tổng hợp `association_rules_summary.json`.
  - [x] Xuất `frequent_itemsets.csv`, `association_rules.csv`, `hit_association_rules.csv`, `association_rules_summary.json` và 2 biểu đồ PNG (`association_rules_scatter.png`, `association_hit_rules.png`) vào `outputs/figures/`.
  - [x] Viết unit test kiểm tra rời rạc hóa hybrid, mã hóa transaction, lọc luật đơn vế phải theo Lift và chạy end-to-end (`tests/test_association_rules.py`).
- **Tệp liên quan:**
  - `src/models/association_rules.py`
  - `tests/test_association_rules.py`
  - `outputs/reports/frequent_itemsets.csv`, `outputs/reports/association_rules.csv`, `outputs/reports/hit_association_rules.csv`, `outputs/reports/association_rules_summary.json` (output)
  - `outputs/figures/` (output)
- **Tiêu chí hoàn thành:** Sinh được tập luật có kiểm soát về số lượng và chất lượng (`Lift >= 1.2`), loại bỏ luật trùng lặp vô nghĩa, unit test đạt 100%.
- **Commit đã thực hiện:**
  - `0a9ec37 feat(rules): implement FP-Growth association rules mining`

---

## Task 9: Điều phối pipeline đầu cuối và báo cáo tổng hợp

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Kết nối toàn bộ các bước từ nạp dữ liệu đến mô hình hóa thành một lệnh chạy thống nhất, xuất dữ liệu tổng hợp cho dashboard và hoàn thiện báo cáo kết quả.
- **Công việc chi tiết:**
  - [x] Xây dựng điểm chạy thống nhất `src/pipeline.py` hỗ trợ `python -m src.pipeline` và tùy chọn `--stage` (`ingest`, `clean`, `eda`, `features`, `classify`, `cluster`, `rules`, `dashboard_data`, `all`), xuất báo cáo thời gian chạy `outputs/reports/pipeline_run_summary.json`.
  - [x] Tổng hợp bảng dữ liệu sạch phục vụ dashboard Streamlit (`data/processed/spotify_dashboard_data.csv`) kết hợp metadata bài hát, nhãn thực tế/dự đoán trung thực (OOF & Hold-out Test), nhãn cụm và 2 tọa độ tính sẵn `pca_1`, `pca_2`.
  - [x] Tạo notebook tổng hợp kết quả, phân tích insights chuyên sâu và khuyến nghị thực tiễn (`notebooks/02_final_report.ipynb`).
  - [x] Viết kiểm thử tích hợp end-to-end (`tests/test_pipeline.py`) chạy toàn bộ 8 bước pipeline trên tập dữ liệu mẫu tổng hợp.
  - [x] Cập nhật hoàn chỉnh `README.md` với hướng dẫn chạy toàn bộ pipeline và tóm tắt kết quả thực nghiệm đạt được.
- **Tệp liên quan:**
  - `src/pipeline.py`
  - `notebooks/02_final_report.ipynb`
  - `tests/test_pipeline.py`
  - `data/processed/spotify_dashboard_data.csv` (output)
  - `outputs/reports/pipeline_run_summary.json` (output)
  - `README.md`
- **Tiêu chí hoàn thành:** Chạy `python -m src.pipeline --stage all` thành công từ đầu đến cuối; toàn bộ unit test và integration test đều đạt.
- **Commit đã thực hiện:**
  - `2fb743c feat(pipeline): add end-to-end pipeline runner and final report`

---

## Task 10: Xây dựng ứng dụng Dashboard tương tác bằng Streamlit

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Xây dựng ứng dụng web dashboard đa trang bằng Streamlit để trực quan hóa toàn bộ kết quả khai phá dữ liệu (EDA, Classification, Clustering, Association Rules) và tích hợp công cụ dự đoán bài hát Hit tương tác theo thời gian thực từ mô hình đã huấn luyện.
- **Công việc chi tiết:**
  - [x] Thiết kế bố cục đa trang chuẩn Streamlit (`>=1.57.0`, `st.navigation` trên thanh top) tại `app/streamlit_app.py` và 4 trang trong `app/app_pages/`, cấu hình giao diện Sáng với màu nhấn `#1DB954` tại `.streamlit/config.toml` và tách logic + cache (`@st.cache_data`, `@st.cache_resource`) trong `app/dashboard_logic.py`.
  - [x] Trang Tổng quan & EDA (`01_overview_eda.py`): KPI tổng quan, bộ lọc thể loại/cụm/explicit/popularity, biểu đồ Altair tương tác, bảng kiểm định Mann-Whitney U và ảnh hưởng nhóm `popularity == 0`.
  - [x] Trang Đánh giá Classification (`02_classification.py`): bảng & biểu đồ so sánh 4 mô hình qua 5-Fold CV & Hold-out Test, thanh trượt tinh chỉnh ngưỡng quyết định cập nhật Confusion Matrix theo thời gian thực, Permutation Feature Importance và đường cong ROC/PR.
  - [x] Trang Dự đoán bài hát Hit tương tác (`03_hit_predictor.py`): nạp nhanh từ bài hát thật mẫu hoặc tự chỉnh thông số, gọi trực tiếp `hit_classifier.joblib` và `cluster_model.joblib` trả về xác suất Hit, cụm âm nhạc, đối chiếu trung bình cụm và Top 5 bài hát thật gần giống nhất.
  - [x] Trang Clustering & Association Rules (`04_clustering_rules.py`): biểu đồ PCA 2D tương tác bằng Altair từ `pca_1`, `pca_2`, so sánh 3 thuật toán phân cụm, bảng hồ sơ 6 cụm, Radar chart và bộ lọc động cho cả 2 nhánh luật FP-Growth.
  - [x] Viết kiểm thử logic thuần và kiểm thử giao diện không trình duyệt bằng `st.testing.v1.AppTest` (`tests/test_dashboard.py`), cập nhật `requirements.txt` và `README.md`.
- **Tệp liên quan:**
  - `.streamlit/config.toml`
  - `app/__init__.py`, `app/dashboard_logic.py`, `app/streamlit_app.py`
  - `app/app_pages/01_overview_eda.py`, `app/app_pages/02_classification.py`, `app/app_pages/03_hit_predictor.py`, `app/app_pages/04_clustering_rules.py`
  - `tests/test_dashboard.py`
  - `requirements.txt`, `README.md`
- **Tiêu chí hoàn thành:** Ứng dụng khởi chạy ổn định bằng `streamlit run app/streamlit_app.py`, hiển thị đầy đủ dữ liệu thật của cả 3 bài toán, dự đoán Hit tương tác hoạt động chính xác với `hit_classifier.joblib`, kiểm thử đạt 100%.
- **Commit đã thực hiện:**
  - `9ac6941 feat(dashboard): build interactive Streamlit dashboard and hit predictor`

---

## Task 11: Nâng cấp chất lượng học thuật, tối ưu Dashboard, Notebook và Kiểm thử

- **Trạng thái:** Đã hoàn thành
- **Mục tiêu:** Khắc phục các điểm hạn chế về phương pháp luận (thiên lệch khử trùng lặp thể loại A-Z, rò rỉ nhẹ IQR, xác suất chưa hiệu chuẩn), bổ sung kiểm định đối chứng (Ablation Audio-Only & Artist-Grouped CV), tối ưu UX/cache cho Dashboard và thực thi lưu sẵn output cho cả 2 notebook.
- **Công việc chi tiết:**
  - [x] Bảo toàn toàn bộ **114 thể loại đa nhãn** vào cột `all_genres` (kèm `genre_count`) trước khi khử trùng lặp `track_id` tại `src/data/clean.py`, thêm báo cáo phân tích mất mát A-Z trong `src/eda/analyze.py`, và mã hóa bằng `MultiLabelGenreEncoder` chuẩn hóa L1 trong `src/features/build_features.py`.
  - [x] Chuyển cắt ngoại lệ IQR sang transformer `IQRClipper` chỉ `fit` trên tập Train trong Pipeline (xử lý riêng `tempo == 0` với cờ `is_zero_tempo`) và áp dụng đồng bộ cho Classification, Clustering, PCA và suy luận bài hát mới.
  - [x] Nâng cấp `src/models/train_classification.py` và `src/models/evaluate_classification.py`: so sánh công bằng 4 mô hình ở cấu hình chuẩn (không tune thiên vị riêng mô hình nào), hiệu chuẩn xác suất bằng `CalibratedClassifierCV(method="isotonic", cv=5)` (giảm Brier Score `0.1440 -> 0.0717`, ECE `0.2117 -> 0.0032`), thêm biểu đồ `classification_calibration_curve.png`, kiểm định **Ablation Audio-Only** và **Artist-Grouped CV (`StratifiedGroupKFold`)**.
  - [x] Bổ sung lập luận chọn `K = 6` vs `K = 7` trong `src/models/clustering.py` và thêm `macro_genre` vào `src/models/association_rules.py` (nâng Lift tối đa nhánh Hit lên `2.06`, Hit rate `22.56%`).
  - [x] Nâng cấp Streamlit Dashboard (`app/`): cache ma trận chuẩn hóa tìm bài hát tương tự, loại bỏ các hằng số hardcode, hỗ trợ đa thể loại và `key = -1..11` ở Hit Predictor, tách 2 trục Y độc lập cho biểu đồ đánh giá K, dải slider `Min Lift` động theo nhánh luật, hiển thị khối Calibration/Ablation/Grouped CV và cảnh báo thân thiện khi thiếu artifact.
  - [x] Nạp `.env` tự động qua `load_environment()` trong `src/config.py`, bổ sung `scipy` vào `requirements.txt`, thêm test tổng hợp không bị `skip` cho `tests/test_dashboard.py` (đạt 50/50 test), và thực thi lưu đầy đủ output cho `notebooks/01_eda.ipynb` và `notebooks/02_final_report.ipynb`.
