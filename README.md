# Spotify Music Data Mining

Dự án khai phá dữ liệu âm nhạc Spotify sử dụng các thuật toán Classification (Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting kèm tinh chỉnh siêu tham số và hiệu chuẩn xác suất), Clustering (K-Means đối chứng Agglomerative Ward & GMM) và Association Rules (FP-Growth) để phân tích đặc điểm âm học và khám phá quy luật trong âm nhạc.

## Tổng quan dự án

**Mục tiêu:**
- Thu thập, kiểm tra chất lượng, làm sạch và trực quan hóa dữ liệu âm nhạc.
- Phân loại bài hát Hit hay Not Hit dựa trên đặc trưng âm học và thể loại.
- Phân cụm bài hát dựa trên tính chất âm thanh bằng thuật toán học không giám sát.
- Khai phá luật kết hợp giữa các đặc trưng âm học bằng FP-Growth.
- Rút ra insights phục vụ hệ thống gợi ý và sản xuất âm nhạc.

**Dữ liệu:**
- Nguồn dữ liệu chính từ Kaggle: `maharshipandya/-spotify-tracks-dataset`.
- Bao gồm đầy đủ metadata bài hát (`track_id`, `artists`, `track_name`, `popularity`, `duration_ms`, `explicit`, `track_genre`) và 11 đặc trưng âm học (Audio Features).

## Quy trình thực hiện (CRISP-DM)

1. **Data Ingestion & Validation** (`src/data/ingest.py`, `src/data/validate.py`):
   - Tải dữ liệu từ Kaggle hoặc đọc file CSV trong `data/raw/`.
   - Chuẩn hóa tên cột, kiểm tra schema, trùng lặp, giá trị thiếu và miền giá trị hợp lệ.
   - Xuất báo cáo chất lượng dữ liệu thô vào `outputs/reports/`.
2. **Data Cleaning**:
   - Loại bỏ bản ghi trùng lặp hoặc thiếu đặc trưng âm học, đồng thời bảo toàn toàn bộ thể loại đa nhãn vào `all_genres` (giữ trọn 114/114 thể loại, tránh thiên lệch khử trùng lặp A-Z).
   - Chuẩn hóa kiểu dữ liệu và trì hoãn bước cắt ngoại lệ IQR sang Pipeline huấn luyện (chỉ `fit` trên tập Train) để loại bỏ rò rỉ dữ liệu.
3. **Exploratory Data Analysis (EDA)**:
   - Phân tích thống kê mô tả, phân phối từng thuộc tính âm học và ảnh hưởng nhóm `popularity == 0`.
   - Phân tích ma trận tương quan đa biến, thể loại đơn nhãn vs đa nhãn (`all_genres`), và kiểm định Mann-Whitney U giữa Hit và Not Hit.
4. **Feature Engineering**:
   - Tạo biến mục tiêu `is_hit` (`popularity >= 60`) cùng các đặc trưng miền bài hát (`artist_count`, `is_collab`, `energy_danceability`, `mood_intensity`, `is_instrumental`, `is_zero_tempo`).
   - Mã hóa toàn bộ **114 thể loại đa nhãn** (`all_genres`) qua `MultiLabelGenreEncoder` chuẩn hóa L1, kết hợp `IQRClipper` (chỉ `fit` trên Train, xử lý riêng `tempo == 0`), `StandardScaler` và `OneHotEncoder` cho `key`, `time_signature` trong `ColumnTransformer` chống rò rỉ dữ liệu (`149` chiều đặc trưng).
5. **Classification**:
   - Huấn luyện, tinh chỉnh siêu tham số `HistGradientBoostingClassifier` và so sánh 4 mô hình phân loại với Stratified 5-Fold Cross-Validation.
   - Hiệu chuẩn xác suất bằng `CalibratedClassifierCV(method="isotonic", cv=5)`, tinh chỉnh ngưỡng trên xác suất OOF đã hiệu chuẩn, đồng thời thực hiện hai kiểm định đối chứng: **Ablation Audio-Only** (bỏ thể loại) và **Artist-Grouped CV (`StratifiedGroupKFold`)** theo nghệ sĩ chính.
   - Đánh giá bằng PR-AUC, ROC-AUC, Brier Score, ECE, Precision, Recall, F1-Score, Confusion Matrix và Permutation Feature Importance.
6. **Clustering**:
   - Phân nhóm bài hát dựa trên 9 đặc trưng âm học liên tục qua Pipeline `IQRClipper -> StandardScaler -> KMeans` (đánh giá `K = 2..10` qua Elbow, Silhouette, Calinski-Harabasz, Davies-Bouldin; chọn `K = 6` trong dải giàu ngữ nghĩa `4..6`) và đối chứng với Agglomerative (Ward) & Gaussian Mixture Model (GMM).
   - Tự động đặt nhãn mô tả cụm, lập hồ sơ cụm và trực quan hóa bằng PCA 2D và Radar Chart.
7. **Association Rules**:
   - Rời rạc hóa kết hợp (Hybrid: phân vị Low/Medium/High cho 6 biến liên tục, ngưỡng nghiệp vụ Spotify cho `instrumentalness`, `speechiness`, `liveness`, cùng `macro_genre` gồm 9 nhóm thể loại lớn).
   - Khai phá hai nhánh luật kết hợp vế phải đơn bằng FP-Growth: luật tổng quát (âm học + cụm + ngữ cảnh) và luật hướng tới `is_hit=Hit` dựa trên Support, Confidence và Lift.
8. **Interactive Dashboard (Streamlit)**:
   - Trực quan hóa kết quả EDA, Classification, Clustering, Association Rules và tích hợp công cụ dự đoán Hit tương tác trên giao diện web Streamlit (`app/streamlit_app.py`).

## Audio Features (11 đặc điểm)

| Feature | Mô tả |
|---|---|
| `danceability` | 0.0 - 1.0: Mức độ phù hợp để nhảy dựa trên nhịp độ và độ ổn định |
| `energy` | 0.0 - 1.0: Cường độ và mức độ sôi động của bài hát |
| `key` | -1 - 11: Tông nhạc chuẩn Pitch Class (C, C#, D, ..., B) |
| `loudness` | dB: Độ lớn âm thanh trung bình của toàn bài hát |
| `mode` | 0 hoặc 1: Gam trưởng (1 - Major) hay gam thứ (0 - Minor) |
| `speechiness` | 0.0 - 1.0: Tỷ lệ lời nói xuất hiện trong bản thu |
| `acousticness` | 0.0 - 1.0: Mức độ âm thanh mộc (không sử dụng nhạc cụ điện tử) |
| `instrumentalness` | 0.0 - 1.0: Mức độ không có giọng hát (nhạc không lời) |
| `liveness` | 0.0 - 1.0: Xác suất bản thu có khán giả / thu âm trực tiếp |
| `valence` | 0.0 - 1.0: Sắc thái cảm xúc tích cực (vui) hay tiêu cực (buồn) |
| `tempo` | BPM: Nhịp độ ước lượng của bài hát |

## Cấu trúc dự án

```text
spotify-music-mining/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── __init__.py
│   ├── dashboard_logic.py
│   ├── streamlit_app.py
│   └── app_pages/
│       ├── 01_overview_eda.py
│       ├── 02_classification.py
│       ├── 03_hit_predictor.py
│       └── 04_clustering_rules.py
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_final_report.ipynb
├── outputs/
│   ├── figures/
│   ├── models/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── pipeline.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── clean.py
│   │   ├── ingest.py
│   │   └── validate.py
│   ├── eda/
│   │   ├── __init__.py
│   │   └── analyze.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── association_rules.py
│   │   ├── clustering.py
│   │   ├── evaluate_classification.py
│   │   └── train_classification.py
│   └── utils/
│       ├── __init__.py
│       └── logger.py
├── tests/
│   ├── __init__.py
│   ├── test_setup.py
│   ├── test_data_ingestion.py
│   ├── test_data_cleaning.py
│   ├── test_eda.py
│   ├── test_features.py
│   ├── test_classification.py
│   ├── test_clustering.py
│   ├── test_association_rules.py
│   ├── test_pipeline.py
│   └── test_dashboard.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Cài đặt và chạy

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường (tùy chọn khi tải từ Kaggle hoặc gọi API)
```bash
cp .env.example .env
# Điền KAGGLE_USERNAME và KAGGLE_KEY nếu cần xác thực Kaggle
```

### 3. Chạy pipeline khai phá dữ liệu
```bash
# Chạy toàn bộ pipeline đầu cuối (ingest -> clean -> eda -> features -> classify -> cluster -> rules -> dashboard_data)
python -m src.pipeline --stage all

# Hoặc nạp trực tiếp từ một file CSV local có sẵn
python -m src.pipeline --stage all --input-csv path/to/spotify_tracks.csv

# Hoặc chạy từng bước riêng lẻ
python -m src.pipeline --stage dashboard_data
```

### 4. Chạy kiểm thử
```bash
python -m pytest -v
```

### 5. Khởi chạy Streamlit Dashboard (sau khi hoàn tất pipeline)
```bash
streamlit run app/streamlit_app.py
```

## Tóm tắt kết quả thực nghiệm (89,725 bài hát sạch, 114 thể loại đa nhãn)

- **Tiền xử lý dữ liệu:** Từ `114,000` bản ghi thô -> `89,725` bài hát duy nhất (`0` NaN, `0` trùng `track_id`, bảo toàn đủ `114` thể loại trong `all_genres` với `16,299` bài đa thể loại, ngưỡng Hit `popularity >= 60` chiếm `10.93%`).
- **Classification (Phân loại Hit / Not Hit):** `HistGradientBoostingClassifier` (sau tinh chỉnh siêu tham số và hiệu chuẩn xác suất Isotonic 5-Fold) dẫn đầu trong 4 mô hình với Stratified 5-Fold CV `PR-AUC = 0.5263`, `ROC-AUC = 0.8881`; trên tập Hold-out Test (`17,945` bài) đạt `PR-AUC = 0.5231` (`0.5238` trước hiệu chuẩn), `ROC-AUC = 0.8870` và `F1 = 0.5100` tại ngưỡng OOF đã hiệu chuẩn `0.285`. Hiệu chuẩn xác suất giúp giảm **Brier Score** từ `0.1267` xuống `0.0703` và **ECE** từ `0.1741` xuống `0.0034` (xác suất dự đoán TB `10.92%` khớp sát nền thực tế `10.93%`).
  - *Kiểm định đối chứng:* Ablation chỉ dùng Audio Features (bỏ thể loại) đạt Test `PR-AUC = 0.2267`, `ROC-AUC = 0.7214`; Artist-Grouped CV (`StratifiedGroupKFold` trên `16,078` nghệ sĩ chính) đạt `PR-AUC = 0.4587`, `ROC-AUC = 0.8686`.
  - *Đặc trưng quan trọng nhất (Permutation Importance):* `all_genres` (`0.3933`), `instrumentalness` (`0.0449`), `loudness` (`0.0324`), `duration_min` (`0.0231`), `acousticness` (`0.0231`).
- **Clustering (Phân cụm âm học):** K-Means trên 9 đặc trưng âm học liên tục chọn `K = 6` (`Silhouette = 0.1850`, `Davies-Bouldin = 1.4764`), vượt trội Agglomerative (Ward) và GMM. Cụm có tỷ lệ Hit cao nhất là `C3 - Upbeat & Danceable` (`14.16%`), thấp nhất là `C2 - Spoken & Speech-Heavy` (`1.52%`).
- **Association Rules (FP-Growth):** Sinh `5,338` luật tổng quát (`Lift` tối đa `11.86`) và `96` luật hướng tới `is_hit=Hit` (`Lift` tối đa `2.06`, nâng tỷ lệ Hit từ `10.93%` lên `22.56%` với tổ hợp `instrumentalness=Vocal AND liveness=Studio AND macro_genre=Pop => is_hit=Hit`).

## Thư viện chính

| Thư viện | Phiên bản tối thiểu | Mục đích |
|---|---|---|
| `pandas` | >=2.0.0 | Xử lý dữ liệu dạng bảng |
| `numpy` | >=1.24.0 | Tính toán số học |
| `scipy` | >=1.11.0 | Kiểm định thống kê (Mann-Whitney U) |
| `scikit-learn` | >=1.3.0 | Tiền xử lý, Classification, Calibration và Clustering |
| `mlxtend` | >=0.23.0 | FP-Growth và Association Rules |
| `kagglehub` | >=0.2.0 | Tải bộ dữ liệu từ Kaggle |
| `pyyaml` | >=6.0 | Đọc cấu hình YAML |
| `matplotlib` | >=3.7.0 | Vẽ biểu đồ tĩnh |
| `seaborn` | >=0.12.0 | Trực quan hóa thống kê |
| `altair` | >=5.0.0 | Biểu đồ tương tác trên dashboard |
| `streamlit` | >=1.57.0 | Xây dựng ứng dụng web dashboard |
| `pytest` | >=7.4.0 | Kiểm thử tự động |
