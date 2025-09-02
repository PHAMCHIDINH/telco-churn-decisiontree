import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Streamlit page config
# -----------------------------
st.set_page_config(page_title="Churn Manager", layout="wide")

st.title("📉 Churn Manager — Phân tích lý do rời bỏ & gợi ý giữ chân")

# -----------------------------
# 1) DATA LOADING & MODEL LOADING
# -----------------------------

@st.cache_resource
def load_saved_model():
    """Load mô hình đã lưu từ file pkl"""
    model_path = "telco_churn_tree_pipeline.pkl"
    if os.path.exists(model_path):
        try:
            pipe = joblib.load(model_path)
            return pipe, True
        except Exception as e:
            st.error(f"Lỗi khi load mô hình: {e}")
            return None, False
    else:
        st.warning(f"Không tìm thấy file mô hình: {model_path}")
        return None, False

def load_cleaned_data():
    """Load dữ liệu đã làm sạch từ file CSV"""
    cleaned_path = "Telco_Churn_Cleaned.csv"
    if os.path.exists(cleaned_path):
        try:
            df = pd.read_csv(cleaned_path)
            return df, True
        except Exception as e:
            st.error(f"Lỗi khi load dữ liệu đã làm sạch: {e}")
            return None, False
    else:
        return None, False

def clean_telco(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch dữ liệu Telco theo quy trình đã định nghĩa"""
    df = df_raw.copy()
    
    # --- 1) Chuẩn hóa chuỗi & ép kiểu số ---
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()

    # Ép kiểu cho TotalCharges
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Chuẩn hóa cột nhị phân Yes/No
    yes_no_cols = [
        c for c in df.columns
        if df[c].dtype == 'object' and set(df[c].dropna().unique()) <= set(['Yes','No','yes','no','YES','NO'])
    ]
    for c in yes_no_cols:
        df[c] = df[c].str.title()

    # SeniorCitizen
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = pd.to_numeric(df['SeniorCitizen'], errors='coerce').fillna(0).astype(int)

    # --- 2) Giảm số mức cho các dịch vụ ---
    internet_service_like = [
        'OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','MultipleLines'
    ]
    for c in internet_service_like:
        if c in df.columns:
            df[c] = df[c].replace({'No internet service':'No', 'No phone service':'No'})

    # --- 3) Xử lý nhãn mục tiêu ---
    if 'Churn' in df.columns and df['Churn'].dtype == 'object':
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # --- 4) Xử lý thiếu cho TotalCharges ---
    if 'TotalCharges' in df.columns:
        if 'tenure' in df.columns:
            mask_tenure0 = df['TotalCharges'].isna() & (df['tenure'] == 0)
            df.loc[mask_tenure0, 'TotalCharges'] = 0.0

        if 'Contract' in df.columns:
            grp_median = df.groupby('Contract')['TotalCharges'].median()
            def fill_totalcharges(row):
                if pd.isna(row['TotalCharges']):
                    return grp_median.get(row['Contract'], np.nan)
                return row['TotalCharges']
            df['TotalCharges'] = df.apply(fill_totalcharges, axis=1)

    # --- 5) Loại bỏ cột không dùng ---
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    return df

st.sidebar.header("📁 Dữ liệu")

# Load mô hình đã lưu
pipe, model_loaded = load_saved_model()

# Tùy chọn sử dụng mô hình
use_saved_model = st.sidebar.radio(
    "Chọn cách sử dụng:",
    ["Dùng mô hình đã lưu + dữ liệu sạch", "Tải file mới và train mô hình"],
    index=0 if model_loaded else 1
)

uploaded = st.sidebar.file_uploader("Tải file CSV (nếu cần)", type=["csv"])

df = None
if use_saved_model == "Dùng mô hình đã lưu + dữ liệu sạch":
    # Ưu tiên dùng dữ liệu đã làm sạch
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.success(f"Đã tải `{uploaded.name}` ({df.shape[0]} dòng, {df.shape[1]} cột)")
    else:
        df_cleaned, data_loaded = load_cleaned_data()
        if data_loaded:
            df = df_cleaned
            st.info("Đang dùng `Telco_Churn_Cleaned.csv` (dữ liệu đã được tiền xử lý).")
        else:
            st.warning("Không tìm thấy file `Telco_Churn_Cleaned.csv`. Hãy upload file hoặc chạy notebook để tạo dữ liệu sạch.")
else:
    # Train mô hình mới với file upload
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.success(f"Đã tải `{uploaded.name}` ({df.shape[0]} dòng, {df.shape[1]} cột)")
    elif os.path.exists("Telco-Customer-Churn.csv"):
        df = pd.read_csv("Telco-Customer-Churn.csv")
        st.info("Đang dùng `Telco-Customer-Churn.csv` trong thư mục hiện tại.")
    else:
        st.warning("Hãy upload CSV Telco hoặc đặt file `Telco-Customer-Churn.csv` cùng thư mục.")

if df is not None:
    # Nếu dùng file gốc (chưa làm sạch), cần tiền xử lý
    if use_saved_model == "Tải file mới và train mô hình":
        if "Churn" in df.columns and df["Churn"].dtype == "object":
            df = clean_telco(df)
            st.info("Đã áp dụng tiền xử lý dữ liệu.")
    
    st.subheader("👀 Nhìn nhanh dữ liệu")
    st.dataframe(df.head(10), use_container_width=True)

    # Phân phối nhãn
    if "Churn" in df.columns:
        st.write("**Phân phối nhãn (Churn):**")
        churn_counts = df["Churn"].value_counts()
        churn_props = df["Churn"].value_counts(normalize=True).round(3)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("Số lượng:", churn_counts)
        with col2:
            st.write("Tỷ lệ:", churn_props)

# -----------------------------
# 2) MODEL PREDICTION
# -----------------------------
if df is not None and "Churn" in df.columns:
    
    # Ngưỡng dự đoán
    threshold = st.sidebar.slider("Ngưỡng p(churn) để gắn nhãn 1", 0.05, 0.95, 0.50, 0.01)
    
    if use_saved_model == "Dùng mô hình đã lưu + dữ liệu sạch" and model_loaded:
        # SỬ DỤNG MÔ HÌNH ĐÃ LƯU
        st.subheader("🤖 Dự đoán bằng mô hình đã lưu")
        
        # Chuẩn bị dữ liệu cho dự đoán
        X = df.drop(columns=["Churn"])
        y_true = df["Churn"]
        
        try:
            # Dự đoán
            proba = pipe.predict_proba(X)[:, 1]
            y_pred = (proba >= threshold).astype(int)
            
            # Tính metrics
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            auc = roc_auc_score(y_true, proba)
            
            # Hiển thị metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{acc:.3f}")
            col2.metric("F1-score", f"{f1:.3f}")
            col3.metric("ROC-AUC", f"{auc:.3f}")
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(4,3))
            im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
            ax.set_title("Confusion Matrix")
            ax.set_xticks([0,1]); ax.set_yticks([0,1])
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_xticklabels(['Stay', 'Churn'])
            ax.set_yticklabels(['Stay', 'Churn'])
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontweight='bold')
            st.pyplot(fig, use_container_width=False)
            
            # Classification report
            st.text("Classification report:\n" + classification_report(y_true, y_pred, digits=3))
            
            # Feature importance
            st.subheader("🔎 Độ quan trọng đặc trưng")
            try:
                feat_names = pipe.named_steps["prep"].get_feature_names_out()
                importances = pipe.named_steps["model"].feature_importances_
                
                # Aggregate theo cột gốc
                orig_cols = []
                for name in feat_names:
                    if name.startswith("cat__"):
                        orig = name.split("__", 1)[1].split("_", 1)[0]
                    elif name.startswith("num__"):
                        orig = name.split("__", 1)[1]
                    else:
                        parts = name.split("__")
                        orig = parts[-1].split("_", 1)[0]
                    orig_cols.append(orig)
                
                agg_imp = (
                    pd.DataFrame({"orig": orig_cols, "imp": importances})
                    .groupby("orig", as_index=False)["imp"].sum()
                    .sort_values("imp", ascending=False)
                )
                st.dataframe(agg_imp.head(15), use_container_width=True)
                
            except Exception as e:
                st.error(f"Lỗi khi tính feature importance: {e}")
            
            # Store results for action suggestions
            st.session_state["X"] = X
            st.session_state["proba"] = proba
            st.session_state["y_pred"] = y_pred
            st.session_state["y_true"] = y_true
            
        except Exception as e:
            st.error(f"Lỗi khi dự đoán: {e}")
            st.error("Đảm bảo dữ liệu có cùng format với dữ liệu training.")
    
    else:
        # TRAIN MÔ HÌNH MỚI
        st.sidebar.header("⚙️ Tham số mô hình mới")
        
        model_name = st.sidebar.selectbox("Chọn mô hình", ["Decision Tree", "Random Forest"], index=0)
        test_size = st.sidebar.slider("Tỷ lệ test", 0.1, 0.4, 0.2, 0.05)
        random_state = st.sidebar.number_input("random_state", 0, 9999, 42)
        
        max_depth = st.sidebar.select_slider("max_depth", options=[3,4,5,6,7,8,10,None], value=5)
        min_samples_leaf = st.sidebar.select_slider("min_samples_leaf", options=[1,5,10,20,50], value=10)
        n_estimators = st.sidebar.select_slider("n_estimators (RF)", options=[100,200,300,400,600], value=400)
        
        # Chuẩn bị X,y
        X = df.drop(columns=["Churn"])
        y = df["Churn"]
        
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        
        preprocess = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols)
        ])
        
        if model_name == "Decision Tree":
            model = DecisionTreeClassifier(
                criterion="gini", max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                class_weight="balanced", random_state=random_state
            )
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=None, min_samples_leaf=min_samples_leaf,
                class_weight="balanced", n_jobs=-1, random_state=random_state
            )
        
        new_pipe = Pipeline([("prep", preprocess), ("model", model)])
        
        train_btn = st.button("🚀 Train mô hình mới")
        if train_btn:
            new_pipe.fit(X_train, y_train)
            
            proba = new_pipe.predict_proba(X_test)[:, 1]
            y_pred = (proba >= threshold).astype(int)
            
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            auc = roc_auc_score(y_test, proba)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{acc:.3f}")
            col2.metric("F1-score", f"{f1:.3f}")
            col3.metric("ROC-AUC", f"{auc:.3f}")
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(4,3))
            im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
            ax.set_title("Confusion Matrix")
            ax.set_xticks([0,1]); ax.set_yticks([0,1])
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, cm[i, j], ha="center", va="center")
            st.pyplot(fig, use_container_width=False)
            
            # Classification report
            st.text("Classification report:\n" + classification_report(y_test, y_pred, digits=3))
            
            # Feature importance
            st.subheader("🔎 Độ quan trọng đặc trưng (aggregate theo cột gốc)")
            feat_names = new_pipe.named_steps["prep"].get_feature_names_out()
            importances = new_pipe.named_steps["model"].feature_importances_
            
            # map từ tên OHE -> tên cột gốc
            orig_cols = []
            for name in feat_names:
                if name.startswith("cat__"):
                    orig = name.split("__", 1)[1].split("_", 1)[0]
                elif name.startswith("num__"):
                    orig = name.split("__", 1)[1]
                else:
                    parts = name.split("__")
                    orig = parts[-1].split("_", 1)[0]
                orig_cols.append(orig)
            
            agg_imp = (
                pd.DataFrame({"orig": orig_cols, "imp": importances})
                .groupby("orig", as_index=False)["imp"].sum()
                .sort_values("imp", ascending=False)
            )
            st.dataframe(agg_imp.head(15), use_container_width=True)
            
            # Store results for action suggestions
            st.session_state["X"] = X_test
            st.session_state["proba"] = proba
            st.session_state["y_pred"] = y_pred
            st.session_state["y_true"] = y_test
            
            # Lưu mô hình mới
            if st.button("💾 Lưu mô hình mới"):
                joblib.dump(new_pipe, "telco_churn_tree_pipeline_new.pkl")
                st.success("Đã lưu mô hình mới: telco_churn_tree_pipeline_new.pkl")

# -----------------------------
# 3) GỢI Ý HÀNH ĐỘNG GIỮ CHÂN
# -----------------------------
if "proba" in st.session_state and "X" in st.session_state:
    def suggest_actions(row: pd.Series):
        recs = []
        if row.get("Contract", None) == "Month-to-month":
            recs.append("🔒 Đề nghị chuyển hợp đồng 1/2 năm kèm -10% tháng đầu")
        
        if row.get("MonthlyCharges", 0) >= 80 and row.get("tenure", 0) <= 6:
            recs.append("💰 Đề xuất gói rẻ hơn hoặc miễn phí 1 tháng dịch vụ bổ sung")
        
        if row.get("OnlineSecurity", "") == "No":
            recs.append("🛡️ Tặng OnlineSecurity 2 tháng")
        
        if row.get("TechSupport", "") == "No":
            recs.append("🔧 Tặng TechSupport 1 tháng + email hướng dẫn")
        
        if row.get("PaymentMethod", "") == "Electronic check":
            recs.append("💳 Mời chuyển Auto-pay tặng voucher 50k")
        
        if (row.get("StreamingTV", "") == "Yes") or (row.get("StreamingMovies","") == "Yes"):
            recs.append("📺 Bundle streaming giảm 15% trong 2 tháng")
        
        if row.get("tenure", 999) <= 3:
            recs.append("📞 CS gọi chào mừng + khảo sát trải nghiệm tuần đầu")
        
        return recs[:3]  # Giới hạn 3 gợi ý
    
    st.subheader("🎯 Danh sách khách hàng rủi ro & gợi ý giữ chân")
    
    X = st.session_state["X"]
    proba = st.session_state["proba"]
    y_pred = st.session_state["y_pred"]
    y_true = st.session_state["y_true"]
    
    result = X.copy()
    result["y_true"] = y_true.values
    result["p_churn"] = proba
    result["y_pred"] = y_pred
    result["actions"] = X.apply(suggest_actions, axis=1)
    
    # Lọc khách hàng rủi ro
    risky = result[result["p_churn"] >= threshold].sort_values("p_churn", ascending=False)
    
    st.write(f"**Số khách hàng rủi ro (p ≥ {threshold:.2f})**: {risky.shape[0]}")
    
    if len(risky) > 0:
        # Hiển thị bảng
        display_cols = ["p_churn", "y_true", "actions"] + [col for col in ["Contract", "tenure", "MonthlyCharges", "PaymentMethod", "OnlineSecurity"] if col in X.columns]
        st.dataframe(risky[display_cols].head(20), use_container_width=True)
        
        # Tải CSV
        csv_bytes = risky.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Tải danh sách rủi ro (.csv)",
            data=csv_bytes,
            file_name="risky_customers.csv",
            mime="text/csv"
        )
    else:
        st.info("Không có khách hàng nào vượt ngưỡng rủi ro.")




else:
    st.stop()

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("© Churn Manager - Streamlit demo với mô hình Decision Tree đã được tối ưu. Sử dụng dữ liệu và mô hình đã lưu để tăng hiệu suất.")
