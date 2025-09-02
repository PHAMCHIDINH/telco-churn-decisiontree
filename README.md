# 📊 Telco Customer Churn Prediction with Decision Tree

Dự đoán khách hàng rời bỏ dịch vụ viễn thông sử dụng Decision Tree và Streamlit Web App.

## 🎯 Mục tiêu dự án

- Phân tích dữ liệu khách hàng viễn thông để tìm hiểu các yếu tố ảnh hưởng đến churn
- Xây dựng mô hình Decision Tree để dự đoán khách hàng có nguy cơ rời bỏ dịch vụ
- Phát triển ứng dụng web để triển khai mô hình và đưa ra gợi ý giữ chân khách hàng

## 📁 Cấu trúc dự án

```
telco-churn-decisiontree/
├── README.md                           # Hướng dẫn dự án
├── requirements.txt                    # Dependencies
├── main.ipynb                         # Jupyter notebook chính
├── app.py                             # Streamlit web application
├── Telco-Customer-Churn.csv           # Dữ liệu gốc
├── Telco_Churn_Cleaned.csv           # Dữ liệu đã làm sạch
├── telco_churn_tree_pipeline.pkl     # Mô hình đã huấn luyện
└── screenshots/                       # Ảnh minh họa
    ├── app_main.png
    ├── confusion_matrix.png
    └── feature_importance.png
```

## 🔧 Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/PHAMCHIDINH/telco-churn-decisiontree.git
cd telco-churn-decisiontree
```

### 2. Tạo môi trường ảo (khuyên dùng)

```bash
python -m venv venv
```

**Trên Windows:**
```bash
.\venv\Scripts\activate
```

**Trên macOS/Linux:**
```bash
source venv/bin/activate
```

### 3. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Cách chạy

### Chạy Jupyter Notebook

```bash
jupyter notebook main.ipynb
```

**Notebook chứa:**
- EDA (Exploratory Data Analysis) với biểu đồ trực quan
- Tiền xử lý dữ liệu đầy đủ
- Huấn luyện mô hình Decision Tree
- Đánh giá mô hình với cross-validation
- Phân tích feature importance

### Chạy Streamlit App

```bash
streamlit run app.py
```

App sẽ mở tại: `http://localhost:8501`

## 📊 Preview ứng dụng

### Giao diện chính
![App Main Interface](screenshots/app_main.png)

### Ma trận nhầm lẫn
![Confusion Matrix](screenshots/confusion_matrix.png)

### Tầm quan trọng đặc trưng
![Feature Importance](screenshots/feature_importance.png)

## 🎯 Tính năng ứng dụng

### 1. **Hai chế độ sử dụng:**
- **Dùng mô hình đã lưu**: Load mô hình và dữ liệu đã được xử lý sẵn (nhanh)
- **Train mô hình mới**: Upload dữ liệu mới và huấn luyện với tham số tùy chỉnh

### 2. **Đánh giá mô hình:**
- Accuracy, Precision, Recall, F1-score, ROC-AUC
- Ma trận nhầm lẫn (Confusion Matrix)
- Classification Report chi tiết

### 3. **Phân tích đặc trưng:**
- Feature Importance được tổng hợp theo cột gốc
- Top 15 yếu tố ảnh hưởng mạnh nhất đến churn

### 4. **Gợi ý hành động giữ chân:**
- **Hợp đồng ngắn hạn** → Khuyến khích hợp đồng dài hạn
- **Phí cao + khách mới** → Đề xuất gói rẻ hơn
- **Thiếu dịch vụ bảo mật** → Tặng OnlineSecurity
- **Không có hỗ trợ kỹ thuật** → Tặng TechSupport
- **Thanh toán Electronic check** → Chuyển Auto-pay
- **Dùng Streaming** → Bundle giảm giá
- **Khách hàng mới** → Chăm sóc đặc biệt

### 5. **Xuất danh sách khách hàng rủi ro:**
- Lọc khách hàng có xác suất churn > threshold
- Xuất file CSV với gợi ý hành động cụ thể
- Sẵn sàng cho CRM team triển khai

## 📈 Kết quả mô hình

```
Cross-validation (5-fold):
- Accuracy : 0.738 ± 0.017
- Precision: 0.505 ± 0.021  
- Recall   : 0.796 ± 0.016
- F1-score : 0.617 ± 0.014
- ROC-AUC  : 0.830 ± 0.010
```

**Top 5 yếu tố quan trọng nhất:**
1. **MonthlyCharges** - Phí hàng tháng
2. **Contract** - Loại hợp đồng
3. **tenure** - Thời gian sử dụng dịch vụ  
4. **TotalCharges** - Tổng chi phí
5. **InternetService** - Loại dịch vụ Internet

## 📊 Dữ liệu

**Dataset:** Telco Customer Churn từ IBM Watson Analytics

**Đặc điểm:**
- **7,043 khách hàng** với 21 đặc trưng
- **Tỷ lệ churn:** 26.5% (1,869 khách hàng rời bỏ)
- **Nhóm đặc trưng:**
  - **Demographics:** Giới tính, tuổi, tình trạng gia đình
  - **Account Info:** Thời gian sử dụng, loại hợp đồng, thanh toán
  - **Services:** Điện thoại, Internet, TV, bảo mật, hỗ trợ
  - **Charges:** Phí hàng tháng, tổng chi phí

## 🛠 Quy trình Machine Learning

### 1. **Thu thập & Hiểu dữ liệu**
- Đọc dữ liệu từ CSV
- Kiểm tra kiểu dữ liệu, missing values
- EDA với biểu đồ trực quan

### 2. **Tiền xử lý dữ liệu** 
- Làm sạch chuỗi, ép kiểu số
- Chuẩn hóa Yes/No, xử lý missing values
- Giảm số mức cho categorical variables
- One-Hot Encoding cho model

### 3. **Xây dựng mô hình**
- Decision Tree với class_weight='balanced'
- Pipeline: Preprocessing → Model
- Grid search cho hyperparameter tuning

### 4. **Đánh giá mô hình**
- Train/Test split stratified
- Cross-validation 5-fold
- Multiple metrics: Accuracy, F1, ROC-AUC

### 5. **Triển khai**
- Lưu model với joblib
- Streamlit web app
- Business rules cho action suggestions

## 📝 Requirements

```txt
streamlit==1.28.1
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
matplotlib==3.7.1
seaborn==0.12.2
joblib==1.3.1
```

## 🤝 Đóng góp

1. Fork repository
2. Tạo feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Tạo Pull Request

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

## 📧 Liên hệ

**PHẠM CHÍ ĐỊNH**
- GitHub: [@PHAMCHIDINH](https://github.com/PHAMCHIDINH)
- Project Link: [https://github.com/PHAMCHIDINH/telco-churn-decisiontree](https://github.com/PHAMCHIDINH/telco-churn-decisiontree)

## 🎓 Tài liệu tham khảo

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [IBM Watson Telco Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)

---

## 🚀 Quick Start

```bash
# Clone repo
git clone https://github.com/PHAMCHIDINH/telco-churn-decisiontree.git
cd telco-churn-decisiontree

# Setup environment  
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py
```

**Happy coding! 🎉**
