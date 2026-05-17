# -*- coding: utf-8 -*-
"""
models.py
Chứa các hàm xử lý dữ liệu và huấn luyện mô hình cho ứng dụng phát hiện gian lận báo cáo tài chính.
Tác vụ:
- load_and_preprocess_data(file_path): đọc và tiền xử lý dữ liệu, trả về X, y
- train_and_evaluate_models(X, y, test_size): chia tập, huấn luyện 3 mô hình, đánh giá và trả về bảng so sánh + mô hình tốt nhất

Ghi chú: Hàm chấp nhận cả đường dẫn file hoặc file-like object (ví dụ st.file_uploader)
"""
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    from xgboost import XGBClassifier
    _HAS_XGBOOST = True
except Exception:
    # Nếu môi trường không cài xgboost, dùng GradientBoostingClassifier thay thế
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    _HAS_XGBOOST = False

# Danh sách các biến đặc trưng sử dụng cho mô hình
FEATURE_COLUMNS = [
    'Total_Assets', 'Total_Liabilities', 'Revenue', 'Operating_Expenses', 'Net_Income',
    'Cash_Flow_Operating', 'Cash_Flow_Investing', 'Cash_Flow_Financing', 'Current_Ratio',
    'Debt_to_Equity', 'Gross_Margin', 'Return_on_Assets', 'Return_on_Equity'
]

TARGET_COLUMN = 'Financial_Status'


def load_and_preprocess_data(file_path):
    """
    Đọc file CSV và tiền xử lý cơ bản.

    Tham số:
    - file_path: đường dẫn tới file CSV hoặc file-like object

    Trả về:
    - X: DataFrame chứa các biến độc lập (FEATURE_COLUMNS)
    - y: Series nhãn (0 = Normal, 1 = Fraud/Anomaly)
    """
    # Đọc dữ liệu: nếu truyền vào DataFrame thì dùng trực tiếp, nếu là đường dẫn hoặc file-like thì đọc CSV
    if isinstance(file_path, pd.DataFrame):
        df = file_path.copy()
    else:
        df = pd.read_csv(file_path)

    # Kiểm tra cột mục tiêu
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Cột mục tiêu '{TARGET_COLUMN}' không tồn tại trong file dữ liệu.")

    # Chuyển nhãn chữ sang nhị phân: 'Normal' -> 0, các giá trị còn lại -> 1
    # Dùng cách vectorized của pandas cho an toàn: đảm bảo gọi .str.strip() và .str.lower() với dấu ngoặc
    try:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower().apply(lambda s: 0 if s == 'normal' else 1)
    except Exception:
        # Nếu có lỗi bất thường, fallback sang hàm an toàn
        def map_target(v):
            try:
                s = str(v).strip().lower()
            except Exception:
                return 1
            return 0 if s == 'normal' else 1
        df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(map_target)

    # Kiểm tra và lấy các feature cần thiết
    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Các cột sau bị thiếu trong dữ liệu: {missing_features}")

    # Lấy X và y; xử lý giá trị thiếu bằng cách thay thế bằng median (cách đơn giản, an toàn)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Nếu có missing values, thay bằng median cột tương ứng
    if X.isnull().sum().sum() > 0:
        X = X.fillna(X.median())

    # Loại bỏ hàng có label thiếu (nếu có)
    mask_label_na = y.isnull()
    if mask_label_na.any():
        X = X.loc[~mask_label_na]
        y = y.loc[~mask_label_na]

    return X, y


def train_and_evaluate_models(X, y, test_size=0.2, random_state=42):
    """
    Chia dữ liệu, huấn luyện 3 mô hình (RandomForest, LogisticRegression, XGBoost) và đánh giá.

    Trả về:
    - results_df: DataFrame so sánh các chỉ số (Accuracy, Precision, Recall, F1)
    - best_model: đối tượng mô hình tốt nhất (đã được huấn luyện trên toàn bộ dữ liệu)
    - best_name: tên mô hình tốt nhất
    - trained_models: dictionary chứa 3 mô hình đã huấn luyện
    """
    # Chia dữ liệu train/test (dùng stratify để giữ tỷ lệ lớp)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y)) > 1 else None
    )

    # Định nghĩa các mô hình
    models = {}

    # Random Forest
    models['Random Forest'] = RandomForestClassifier(n_estimators=100, random_state=random_state)

    # Logistic Regression (dùng pipeline với StandardScaler)
    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=2000, random_state=random_state))
    ])
    models['Logistic Regression'] = lr_pipeline

    # XGBoost hoặc fallback
    if _HAS_XGBOOST:
        models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state)
    else:
        models['XGBoost'] = XGBClassifier(random_state=random_state)

    # Huấn luyện và đánh giá
    records = []
    trained_models = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        records.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1})
        trained_models[name] = clf

    results_df = pd.DataFrame(records).set_index('Model')

    # Chọn mô hình tốt nhất theo F1-Score
    best_name = results_df['F1-Score'].idxmax()
    best_model = trained_models[best_name]

    # Để sử dụng mô hình cho dự đoán trên toàn bộ dữ liệu thực tế, fit lại mô hình tốt nhất trên toàn bộ X, y
    try:
        best_model.fit(X, y)
    except Exception:
        # Nếu không thể fit lại (hiếm xảy ra), giữ phiên bản đã huấn luyện trên train
        pass

    return results_df, best_model, best_name, trained_models


def get_feature_importance(model, features):
    """
    Trích xuất mức độ quan trọng của các biến tài chính từ mô hình tốt nhất.

    - Với RandomForest hoặc XGBoost: dùng feature_importances_
    - Với LogisticRegression: dùng giá trị tuyệt đối của hệ số coef_
    """
    importance_values = None

    # Nếu model là pipeline, lấy bước cuối cùng
    if hasattr(model, 'named_steps'):
        last_step = list(model.named_steps.values())[-1]
    else:
        last_step = model

    if hasattr(last_step, 'feature_importances_'):
        importance_values = last_step.feature_importances_
    elif hasattr(last_step, 'coef_'):
        importance_values = np.abs(last_step.coef_).ravel()
    else:
        raise ValueError('Mô hình không hỗ trợ trích xuất mức độ quan trọng của các biến.')

    if len(importance_values) != len(features):
        raise ValueError('Số lượng feature importance không khớp với số lượng biến đầu vào.')

    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': importance_values
    })
    importance_df = importance_df.sort_values(by='Importance', ascending=False).reset_index(drop=True)
    return importance_df
