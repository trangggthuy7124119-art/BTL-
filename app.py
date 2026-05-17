# -*- coding: utf-8 -*-
"""
app.py
Giao diện Streamlit đa trang cho ứng dụng Phát hiện Gian lận Báo cáo Tài chính.

Trang:
- Tổng quan: hiển thị dữ liệu gốc, thống kê và biểu đồ nhãn
- Phân tích & Huấn luyện: huấn luyện mô hình, so sánh hiệu suất và hiển thị biểu đồ
- Dự đoán & Kết luận: dự đoán báo cáo mới, biểu đồ phần trăm và kết luận tự động

Ghi chú: tất cả giao diện và chú thích hiển thị bằng tiếng Việt
"""
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

import models

# Bản đồ dịch tên cột (tiếng Anh -> tiếng Việt)
COLUMN_TRANSLATIONS = {
    'Total_Assets': 'Tổng tài sản',
    'Total_Liabilities': 'Tổng nợ phải trả',
    'Revenue': 'Doanh thu',
    'Operating_Expenses': 'Chi phí hoạt động',
    'Net_Income': 'Lợi nhuận ròng',
    'Cash_Flow_Operating': 'Dòng tiền từ HĐ kinh doanh',
    'Cash_Flow_Investing': 'Dòng tiền từ HĐ đầu tư',
    'Cash_Flow_Financing': 'Dòng tiền từ HĐ tài chính',
    'Current_Ratio': 'Hệ số thanh toán hiện hành',
    'Debt_to_Equity': 'Hệ số Nợ trên Vốn chủ sở hữu',
    'Gross_Margin': 'Biên lợi nhuận gộp',
    'Return_on_Assets': 'Tỷ suất sinh lời trên tài sản (ROA)',
    'Return_on_Equity': 'Tỷ suất sinh lời trên vốn chủ sở hữu (ROE)',
    'Financial_Status': 'Trạng thái tài chính'
}

DEFAULT_TRAIN_FILE = 'Financial Statement Anomaly Dataset.csv'


def translate_df_columns(df):
    """Trả về DataFrame với tên cột đã dịch sang tiếng Việt."""
    df_copy = df.copy()
    df_copy.columns = [COLUMN_TRANSLATIONS.get(col, col) for col in df.columns]
    return df_copy


def load_training_dataframe(uploaded_file=None):
    """Đọc dữ liệu huấn luyện từ tệp mặc định hoặc tệp upload nếu không có file mặc định."""
    if os.path.exists(DEFAULT_TRAIN_FILE):
        return pd.read_csv(DEFAULT_TRAIN_FILE)

    if uploaded_file is not None:
        try:
            return pd.read_csv(uploaded_file)
        except Exception as e:
            st.sidebar.error('Không thể đọc file huấn luyện đã tải lên: ' + str(e))
    return None


def main():
    st.set_page_config(page_title='Phát hiện Gian lận Báo cáo Tài chính', layout='wide')
    st.title('Ứng dụng Phát hiện Gian lận Báo cáo Tài chính')

    st.sidebar.header('Cài đặt và Tải file')
    page = st.sidebar.radio('Chọn trang', ['Tổng quan', 'Phân tích & Huấn luyện', 'Dự đoán & Kết luận'])
    test_size = st.sidebar.slider('Tỷ lệ tập Test', min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    st.sidebar.markdown('---')
    st.sidebar.write('Tải file báo cáo mới để dự đoán (CSV):')
    uploaded_predict_file = st.sidebar.file_uploader('File báo cáo mới', type=['csv'], key='predict_file')

    uploaded_train_file = None
    if not os.path.exists(DEFAULT_TRAIN_FILE):
        st.sidebar.write('Dữ liệu huấn luyện mặc định không tìm thấy. Vui lòng tải file huấn luyện ở đây:')
        uploaded_train_file = st.sidebar.file_uploader('File huấn luyện (CSV)', type=['csv'], key='train_file')

    df_train = load_training_dataframe(uploaded_train_file)

    if 'best_model' not in st.session_state:
        st.session_state['best_model'] = None
        st.session_state['best_model_name'] = None
        st.session_state['trained_models'] = {}

    if page == 'Tổng quan':
        st.header('Tổng quan dữ liệu huấn luyện')

        if df_train is None:
            st.warning('Không tìm thấy file dữ liệu huấn luyện. Vui lòng tải file "Financial Statement Anomaly Dataset.csv" vào cùng thư mục ứng dụng hoặc tải lên ở Sidebar.')
            return

        st.subheader('Xem nhanh dữ liệu')
        st.dataframe(translate_df_columns(df_train).head())

        n_rows, n_cols = df_train.shape
        n_missing = int(df_train.isnull().sum().sum())
        st.markdown(f'- **Kích thước dữ liệu:** {n_rows} hàng, {n_cols} cột')
        st.markdown(f'- **Số ô thiếu (missing values):** {n_missing}')

        if models.TARGET_COLUMN in df_train.columns:
            counts = df_train[models.TARGET_COLUMN].astype(str).str.strip().value_counts()
            counts.index = ['Bình thường' if i.lower() == 'normal' else 'Gian lận' for i in counts.index]
            st.subheader('Phân bố nhãn (Bình thường vs Gian lận)')
            st.bar_chart(counts)
        else:
            st.info('Dữ liệu không chứa cột mục tiêu Financial_Status để thống kê nhãn.')

    elif page == 'Phân tích & Huấn luyện':
        st.header('Phân tích & Huấn luyện mô hình')

        if df_train is None:
            st.warning('Không tìm thấy file dữ liệu huấn luyện. Vui lòng tải file "Financial Statement Anomaly Dataset.csv" vào cùng thư mục ứng dụng hoặc tải lên ở Sidebar.')
            return

        st.write('Nhấn nút bên dưới để huấn luyện các mô hình và so sánh hiệu suất.')
        if st.button('Huấn luyện Mô hình'):
            with st.spinner('Đang tiền xử lý dữ liệu và huấn luyện...'):
                try:
                    X, y = models.load_and_preprocess_data(df_train)
                except Exception as e:
                    st.error('Lỗi khi tiền xử lý dữ liệu: ' + str(e))
                    return

                results_df, best_model, best_name, trained_models = models.train_and_evaluate_models(X, y, test_size=test_size)

                st.subheader('Bảng so sánh hiệu suất mô hình')
                results_display = results_df.copy()
                results_display.columns = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
                results_pct = results_display.apply(lambda col: col.map(lambda v: f"{v*100:.2f}%"))
                st.table(results_pct)

                metrics_long = results_df.reset_index().melt(
                    id_vars='Model',
                    value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                    var_name='Chỉ số',
                    value_name='Giá trị'
                )
                fig_compare = px.bar(
                    metrics_long,
                    x='Model',
                    y='Giá trị',
                    color='Chỉ số',
                    barmode='group',
                    title='So sánh hiệu suất các mô hình',
                    labels={'Giá trị': 'Giá trị', 'Model': 'Mô hình', 'Chỉ số': 'Chỉ số'}
                )
                fig_compare.update_layout(yaxis_tickformat='.0%', legend_title_text='Chỉ số')
                st.plotly_chart(fig_compare, width='stretch')

                try:
                    importance_df = models.get_feature_importance(best_model, models.FEATURE_COLUMNS)
                    importance_df['Tên chỉ số'] = importance_df['Feature'].map(COLUMN_TRANSLATIONS).fillna(importance_df['Feature'])
                    fig_importance = px.bar(
                        importance_df.sort_values(by='Importance', ascending=True),
                        x='Importance',
                        y='Tên chỉ số',
                        orientation='h',
                        title='Mức độ quan trọng của các chỉ số tài chính',
                        labels={'Importance': 'Mức độ quan trọng', 'Tên chỉ số': 'Chỉ số tài chính'}
                    )
                    fig_importance.update_layout(yaxis=dict(automargin=True))
                    st.plotly_chart(fig_importance, width='stretch')
                except Exception as exc:
                    st.info('Không thể hiển thị mức độ quan trọng các biến cho mô hình hiện tại: ' + str(exc))

                best_by_recall = results_df['Recall'].idxmax()
                best_by_f1 = results_df['F1-Score'].idxmax()
                st.subheader('Khuyến nghị lựa chọn mô hình')
                st.markdown(f'- Mô hình có **F1-Score** cao nhất: **{best_by_f1}**.')
                st.markdown(f'- Mô hình có **Recall** cao nhất: **{best_by_recall}**.')
                st.markdown('Trong kiểm toán và phát hiện gian lận, ưu tiên **Recall** và **F1-Score** để giảm nguy cơ bỏ sót các trường hợp gian lận. Accuracy có thể bị ảnh hưởng bởi dữ liệu mất cân bằng và không phản ánh đủ khả năng phát hiện rủi ro.')
                st.success(f'Hoàn thành huấn luyện. Mô hình tốt nhất theo F1-Score là: **{best_name}**. Đã lưu mô hình vào phiên làm việc.')

                st.session_state['best_model'] = best_model
                st.session_state['best_model_name'] = best_name
                st.session_state['trained_models'] = trained_models

    elif page == 'Dự đoán & Kết luận':
        st.header('Dự đoán & Kết luận trên báo cáo mới')

        if not st.session_state.get('trained_models'):
            st.warning('Chưa có mô hình được huấn luyện. Vui lòng qua trang "Phân tích & Huấn luyện" để huấn luyện 3 mô hình trước.')
            return

        if uploaded_predict_file is None:
            st.info('Vui lòng tải file báo cáo mới ở Sidebar để thực hiện dự đoán.')
            return

        model_options = ['XGBoost', 'Random Forest', 'Logistic Regression']
        default_model_name = st.session_state.get('best_model_name') if st.session_state.get('best_model_name') in model_options else 'XGBoost'
        selected_model_name = st.selectbox(
            'Chọn mô hình AI muốn sử dụng để rà soát:',
            model_options,
            index=model_options.index(default_model_name)
        )

        selected_model = st.session_state['trained_models'].get(selected_model_name)
        if selected_model is None:
            st.error('Không tìm thấy mô hình đã huấn luyện tương ứng. Vui lòng huấn luyện lại ở trang Phân tích & Huấn luyện.')
            return

        if st.button('Dự đoán gian lận'):
            with st.spinner('Đang đọc file và dự đoán...'):
                try:
                    df_new = pd.read_csv(uploaded_predict_file)
                except Exception as e:
                    st.error('Không thể đọc file báo cáo mới: ' + str(e))
                    return

                missing_features = [c for c in models.FEATURE_COLUMNS if c not in df_new.columns]
                if missing_features:
                    st.error('File báo cáo mới thiếu các cột sau (không thể dự đoán): ' + str(missing_features))
                    return

                X_new = df_new[models.FEATURE_COLUMNS].copy()
                if X_new.isnull().sum().sum() > 0:
                    X_new = X_new.fillna(X_new.median())

                model = selected_model
                try:
                    preds = model.predict(X_new)
                except Exception as e:
                    st.error('Lỗi khi dự đoán: ' + str(e))
                    return

                df_result = df_new.copy()
                df_result['Kết quả Dự đoán'] = ['Bình thường' if int(p) == 0 else 'Gian lận' for p in preds]

                counts = df_result['Kết quả Dự đoán'].value_counts()
                counts = counts.reindex(['Bình thường', 'Gian lận'], fill_value=0)

                st.subheader('Tổng quan kết quả dự đoán')
                st.write(counts.to_frame(name='Số lượng'))

                fig_pie = px.pie(
                    names=counts.index,
                    values=counts.values,
                    title='Tỷ lệ dự đoán Bình thường và Có dấu hiệu Gian lận',
                    color_discrete_sequence=['#2ca02c', '#d62728']
                )
                fig_pie.update_traces(textinfo='percent+label')
                st.plotly_chart(fig_pie, width='stretch')

                fraud_count = int((np.array(preds) == 1).sum())
                if fraud_count > 0:
                    st.error(f'🔴 KẾT LUẬN: Hệ thống phát hiện có {fraud_count} báo cáo có dấu hiệu GIAN LẬN tài chính. Khuyến nghị phòng kiểm toán cần tiến hành kiểm tra kỹ hơn, rà soát sâu vào các chỉ số bất thường.')
                else:
                    st.success('🟢 KẾT LUẬN: Không phát hiện dấu hiệu gian lận tài chính trong tệp báo cáo này. Các chỉ số nằm trong ngưỡng an toàn.')

                st.subheader('Bảng kết quả chi tiết')
                st.dataframe(translate_df_columns(df_result))

                csv_bytes = df_result.to_csv(index=False).encode('utf-8')
                st.download_button('Tải kết quả về (CSV)', data=csv_bytes, file_name='prediction_results.csv', mime='text/csv')


if __name__ == '__main__':
    main()
