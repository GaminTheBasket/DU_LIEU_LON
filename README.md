# Pipeline Khai Thác Dữ Liệu Đặt Phòng Khách Sạn

Dự án khai thác dữ liệu toàn diện để phân tích hủy đặt phòng khách sạn sử dụng kỹ thuật học máy và khai thác dữ liệu.

## Cấu Trúc Dự Án

```
├── configs/                 # File cấu hình
├── data/
│   ├── raw/                # File dữ liệu thô
│   └── processed/          # Dữ liệu đã xử lý/làm sạch
├── notebooks/              # Jupyter notebooks
│   ├── 01_eda.ipynb                    # Phân tích khám phá dữ liệu
│   ├── 02_preprocess_feature.ipynb     # Tiền xử lý dữ liệu & kỹ thuật đặc trưng
│   ├── 03_mining_or_clustering.ipynb   # Khai thác dữ liệu & phân cụm
│   ├── 04_modeling.ipynb              # Huấn luyện mô hình & so sánh
│   ├── 05_evaluation_report.ipynb     # Đánh giá mô hình & báo cáo
│   └── 06_full_pipeline_demo.ipynb    # Trình diễn pipeline hoàn chỉnh
├── outputs/
│   ├── figures/            # Biểu đồ và trực quan hóa đã tạo
│   ├── models/             # File mô hình đã lưu
│   └── reports/            # Báo cáo đánh giá và metrics
├── scripts/                # Scripts tiện ích
├── src/                    # Modules mã nguồn
│   ├── data/               # Tải dữ liệu và làm sạch
│   ├── features/           # Kỹ thuật đặc trưng
│   ├── mining/             # Thuật toán khai thác dữ liệu
│   ├── models/             # Triển khai mô hình ML
│   ├── evaluation/         # Metrics đánh giá mô hình
│   └── visualization/      # Tiện ích vẽ biểu đồ
└── requirements.txt        # Dependencies Python
```

## Cài Đặt

1. Clone repository
2. Cài đặt dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Pipeline Khai Thác Dữ Liệu

### 1. Tải Dữ Liệu & Làm Sạch (`src/data/`)
- **load_data()**: Tải dữ liệu CSV với xử lý lỗi
- **handle_missing()**: Điền giá trị thiếu (trung vị cho số, mode cho phân loại)
- **handle_outliers()**: Loại bỏ ngoại lệ sử dụng phương pháp IQR

### 2. Kỹ Thuật Đặc Trưng (`src/features/`)
- **add_season_feature()**: Thêm danh mục mùa dựa trên tháng đến
- **discretize_lead_time()**: Phân loại lead time thành các nhóm
- **encode_features()**: Mã hóa nhãn biến phân loại

### 3. Khai Thác Dữ Liệu (`src/mining/`)
- **Luật Kết Hợp**: Khám phá mẫu sử dụng thuật toán Apriori
- **Phân Cụm**: Phân đoạn khách hàng K-means với phân tích silhouette
- **Phát Hiện Bất Thường**: Isolation Forest và LOF để phát hiện ngoại lệ

### 4. Mô Hình Hóa (`src/models/`)
- **Học Có Giám Sát**:
  - Random Forest (với cân bằng lớp)
  - Logistic Regression
  - XGBoost (tùy chọn, yêu cầu `pip install xgboost`)
- **Học Bán Giám Sát**: Bộ phân loại self-training
- **Dự Báo Chuỗi Thời Gian**: Mô hình ARIMA cho xu hướng hủy

### 5. Đánh Giá (`src/evaluation/`)
- **Metrics**: F1-score, PR-AUC, độ chính xác, ma trận nhầm lẫn
- **Báo Cáo**: Báo cáo CSV/text tự động và biểu đồ so sánh

### 6. Trực Quan Hóa (`src/visualization/`)
- Phân phối đặc trưng
- Ma trận tương quan
- Phân tích tỷ lệ hủy theo đặc trưng

## Bắt Đầu Nhanh

### Chạy Demo Pipeline Hoàn Chỉnh
```bash
jupyter notebook notebooks/06_full_pipeline_demo.ipynb
```

Notebook này trình diễn toàn bộ pipeline từ tải dữ liệu đến báo cáo cuối cùng.

### Các Thành Phần Riêng Lẻ

#### Xử Lý Dữ Liệu
```python
from src.data import load_data, handle_missing, handle_outliers
from src.features import add_season_feature, discretize_lead_time, encode_features

df = load_data("data/raw/hotel_bookings.csv")
df = handle_missing(df)
df = handle_outliers(df)
df = add_season_feature(df)
df = discretize_lead_time(df)
df = encode_features(df)
```

#### Huấn Luyện Mô Hình
```python
from src.models import train_random_forest, train_xgboost
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Huấn luyện Random Forest
rf_result = train_random_forest(X_train, y_train, X_test, y_test)
print(f"F1: {rf_result['metrics']['f1']:.4f}")

# Huấn luyện XGBoost (nếu khả dụng)
try:
    xgb_result = train_xgboost(X_train, y_train, X_test, y_test)
    print(f"XGBoost F1: {xgb_result['metrics']['f1']:.4f}")
except ImportError:
    print("XGBoost chưa cài đặt")
```

#### Khai Thác Dữ Liệu
```python
from src.mining import find_association_rules, perform_kmeans_clustering

# Luật kết hợp
rules = find_association_rules(binary_data)

# Phân cụm
labels, score = perform_kmeans_clustering(X, n_clusters=3)
```

#### Đánh Giá & Báo Cáo
```python
from src.evaluation import generate_evaluation_report, save_model_comparison_plot

results = {"Random Forest": rf_result["metrics"], "XGBoost": xgb_result["metrics"]}
report = generate_evaluation_report(results, "outputs/reports/comparison.csv")
plot_path = save_model_comparison_plot(results, "outputs/figures/comparison.png")
```

## Tính Năng Chính

- **Kiến Trúc Module**: Mỗi thành phần độc lập và có thể tái sử dụng
- **Đánh Giá Toàn Diện**: Nhiều metrics và báo cáo tự động
- **Bộ Khai Thác Dữ Liệu**: Luật kết hợp, phân cụm, và phát hiện bất thường
- **Nhiều Thuật Toán ML**: Từ logistic regression đơn giản đến XGBoost nâng cao
- **Phân Tích Chuỗi Thời Gian**: Dự báo ARIMA cho xu hướng hủy
- **Trực Quan Hóa Phong Phú**: Vẽ biểu đồ tự động cho EDA và kết quả
- **Sẵn Sàng Production**: Xử lý lỗi và logging toàn diện

## Hiệu Suất Mô Hình

Dựa trên dataset đặt phòng khách sạn, metrics hiệu suất điển hình:

| Mô Hình | Độ Chính Xác | F1-Score | PR-AUC |
|---------|--------------|----------|--------|
| Random Forest | ~0.85 | ~0.82 | ~0.89 |
| XGBoost | ~0.86 | ~0.83 | ~0.90 |
| Logistic Regression | ~0.80 | ~0.75 | ~0.82 |

*Lưu ý: Hiệu suất thực tế có thể thay đổi dựa trên tiền xử lý dữ liệu và lựa chọn đặc trưng.*

## Đầu Ra

Tất cả kết quả phân tích được lưu vào thư mục `outputs/`:

- `outputs/figures/`: Biểu đồ và trực quan hóa
- `outputs/models/`: Artifacts mô hình đã huấn luyện
- `outputs/reports/`: Báo cáo CSV và tóm tắt đánh giá
- `outputs/tables/`: Bảng dữ liệu đã xử lý

## Dependencies

- pandas: Thao tác dữ liệu
- scikit-learn: Thuật toán học máy
- xgboost: Gradient boosting (tùy chọn)
- mlxtend: Khai thác luật kết hợp
- statsmodels: Phân tích chuỗi thời gian
- matplotlib/seaborn: Trực quan hóa

## Đóng Góp

1. Tuân theo cấu trúc module
2. Thêm unit tests cho hàm mới
3. Cập nhật tài liệu
4. Đảm bảo tương thích với pipeline hiện có

## Giấy Phép

Dự án này dành cho mục đích giáo dục.