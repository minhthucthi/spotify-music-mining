# Spotify Music Data Mining

Dự án khai phá dữ liệu âm nhạc Spotify theo quy trình chuẩn CRISP-DM và kiến trúc module hóa, giải quyết 3 bài toán: Phân loại bài hát Hit/Not Hit (Classification), Phân cụm đặc trưng âm học (Clustering) và Khai phá luật kết hợp (Association Rules).

## Các điểm tối ưu so với phiên bản ban đầu

1. **Nguồn dữ liệu thống nhất:** Sử dụng 1 bộ dữ liệu Kaggle chuẩn có sẵn đầy đủ cả metadata lẫn 11 audio features (`maharshipandya/-spotify-tracks-dataset`), loại bỏ việc ghép chắp vá từ nhiều nguồn lệch schema.
2. **Không điền khuyết giả tạo:** Loại bỏ cách điền audio features bằng trung bình nghệ sĩ (`artist_name`) và nội suy tuyến tính (`interpolate(method='linear')`) trên dữ liệu không phải chuỗi thời gian.
3. **Chống rò rỉ dữ liệu (No Data Leakage):** Mọi phép biến đổi phụ thuộc phân phối dữ liệu (`MinMaxScaler`, `StandardScaler`, imputer nếu có) chỉ được fit trên tập huấn luyện (`X_train`) thông qua `sklearn.pipeline.Pipeline` sau khi đã tách tập train/test.
4. **Xử lý ngoại lệ có chọn lọc:** Không cắt ngưỡng `1.5 * IQR` đối với các đặc trưng lệch tự nhiên (`instrumentalness`, `speechiness`, `liveness`).
5. **Tận dụng đặc trưng thể loại (Genre):** Giữ lại Top-N thể loại phổ biến nhất (`top_n_genres: 20`) và nhóm phần còn lại thành `other` thay vì tạo hàng trăm cột one-hot rồi loại bỏ trước khi huấn luyện.
6. **Đánh giá mô hình chặt chẽ:** So sánh nhiều mô hình (Decision Tree, Random Forest, Gradient Boosting / Logistic Regression), đánh giá bằng Stratified K-Fold Cross-Validation, ROC-AUC, Precision-Recall, và chỉ xuất dự đoán trung thực trên tập kiểm thử (hoặc out-of-fold).
7. **Phân cụm và luật kết hợp tinh gọn:** Kết hợp K-Means với thuật toán đối chứng (Hierarchical / DBSCAN), phân tích hồ sơ cụm chi tiết; rời rạc hóa đặc trưng theo phân vị (Low/Medium/High) và lọc luật kết hợp có ý nghĩa (`Lift > 1.2`).

## Cấu trúc thư mục

```text
spotify-music-mining/
├── config/
│   └── config.yaml          # Cấu hình trung tâm cho toàn bộ pipeline
├── data/
│   ├── raw/                 # Dữ liệu thô tải về
│   ├── interim/             # Dữ liệu trung gian sau làm sạch
│   └── processed/           # Dữ liệu đầu vào/đầu ra cho ML
├── notebooks/               # Notebooks khám phá dữ liệu và trực quan hóa báo cáo
├── outputs/
│   ├── figures/             # Biểu đồ xuất ra
│   ├── models/              # Mô hình đã huấn luyện (.joblib)
│   └── reports/             # Báo cáo đánh giá metrics, cluster profiles, rules
├── src/
│   ├── __init__.py
│   ├── config.py            # Đọc config.yaml và chuẩn hóa đường dẫn
│   └── utils/
│       ├── __init__.py
│       └── logger.py        # Cấu hình logging thống nhất
├── tests/
│   ├── __init__.py
│   └── test_setup.py        # Kiểm thử cấu hình và khởi tạo dự án
├── .env.example             # Mẫu biến môi trường (Kaggle / Spotify API)
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Lộ trình triển khai theo giai đoạn (Workflow chuẩn)

- **Giai đoạn 1 - Project Setup & Architecture** (Đã hoàn thành): Thiết lập cấu trúc thư mục, cấu hình trung tâm (`config/config.yaml`), logging, kiểm thử nền tảng và khởi tạo Git.
- **Giai đoạn 2 - Data Ingestion & Schema Validation** (Kế hoạch): Tải dữ liệu từ nguồn Kaggle thống nhất, kiểm tra schema, kiểu dữ liệu, trùng lặp `track_id` và xuất báo cáo chất lượng dữ liệu đầu vào.
- **Giai đoạn 3 - Data Cleaning & Integrity** (Kế hoạch): Làm sạch bản ghi thiếu/trùng lặp, chuẩn hóa đơn vị và kiểu dữ liệu, xử lý ngoại lệ hợp lý (bảo toàn nhóm đặc trưng lệch phân phối).
- **Giai đoạn 4 - Exploratory Data Analysis (EDA)** (Kế hoạch): Phân tích phân phối đơn biến, tương quan đa biến, phân tích thể loại, độ phổ biến và xuất các biểu đồ phân tích.
- **Giai đoạn 5 - Feature Engineering & Anti-Leakage Split** (Kế hoạch): Tạo nhãn `is_hit`, mã hóa Top-N thể loại, tách tập Train/Test theo `stratify` trước khi fit bất kỳ bộ biến đổi dữ liệu nào.
- **Giai đoạn 6 - Classification Modeling & Evaluation** (Kế hoạch): Xây dựng `Pipeline` huấn luyện và so sánh Decision Tree, Random Forest, Gradient Boosting với Stratified K-Fold CV, ROC-AUC, Confusion Matrix và Feature Importance.
- **Giai đoạn 7 - Clustering Analysis** (Kế hoạch): Tối ưu số cụm K-Means (Elbow, Silhouette, Calinski-Harabasz), đối chứng với DBSCAN/Hierarchical, phân tích đặc trưng từng cụm qua PCA/Radar chart.
- **Giai đoạn 8 - Association Rules Mining** (Kế hoạch): Rời rạc hóa đặc trưng theo phân vị (Low/Medium/High), chạy FP-Growth, lọc luật không tầm thường theo Support/Confidence/Lift và diễn giải kết quả.
- **Giai đoạn 9 - Pipeline Orchestration & Reporting** (Kế hoạch): Ghép thành script chạy end-to-end, xuất báo cáo tổng hợp và dữ liệu sạch cho dashboard (Power BI).

## Cài đặt và kiểm thử

```bash
pip install -r requirements.txt
pytest
```
