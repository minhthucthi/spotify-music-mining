"""Main entrypoint for the Spotify Music Data Mining Streamlit dashboard."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Spotify Music Data Mining",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/01_overview_eda.py",
            title="Tổng quan và EDA",
            url_path="overview",
            help="Tổng quan 89,725 bài hát sạch, bộ lọc thể loại/cụm, phân bố popularity và kiểm định Mann-Whitney U.",
        ),
        st.Page(
            "app_pages/02_classification.py",
            title="Đánh giá phân loại",
            url_path="classification",
            help="So sánh 4 mô hình qua Stratified 5-Fold CV và Hold-out Test, tinh chỉnh ngưỡng trực tiếp và Feature Importance.",
        ),
        st.Page(
            "app_pages/03_hit_predictor.py",
            title="Dự đoán bài hát Hit",
            url_path="predictor",
            help="Nhập hoặc nạp bài hát mẫu để dự đoán xác suất Hit, gán cụm âm nhạc và tìm 5 bài hát thật tương tự nhất.",
        ),
        st.Page(
            "app_pages/04_clustering_rules.py",
            title="Phân cụm và luật kết hợp",
            url_path="clustering-rules",
            help="Khám phá 6 cụm K-Means qua PCA 2D tương tác và lọc các luật kết hợp FP-Growth.",
        ),
    ],
    position="top",
)

st.title(page.title)
page.run()
