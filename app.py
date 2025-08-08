# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ===================== 路径设置 =====================
MODEL_PATH  = os.path.join("models", "ann_model.pkl")
SCALER_PATH = os.path.join("artifacts", "ann_scaler.pkl")  # 训练时保存的 StandardScaler

# 训练时特征顺序（务必与训练一致）
FEATURES = [
    "GENDER", "AGE", "RACE", "PIR", "EDUCATION",
    "BMI", "ACTIVITY", "SMOKING", "DIABETES", "CANCER"
]

# ===================== 字段显示名（中英对照） =====================
DISPLAY = {
    "GENDER":   "性别 Gender",
    "AGE":      "年龄 Age",
    "RACE":     "种族 Race",
    "PIR":      "贫困收入比 PIR (0–5)",
    "EDUCATION":"教育程度 Education",
    "BMI":      "体质指数 BMI",
    "ACTIVITY": "体力活动 Physical Activity",
    "SMOKING":  "吸烟状况 Smoking Status",
    "DIABETES": "糖尿病 Diabetes",
    "CANCER":   "癌症病史 Cancer History",
}

# ===================== 分类变量映射（显示 -> 编码） =====================
CHOICES = {
    "GENDER": {  # 1=男, 2=女
        "男 Male": 1,
        "女 Female": 2,
    },
    "RACE": {  # 1..5
        "墨西哥裔美国人 Mexican American": 1,
        "其他西语裔 Other Hispanic": 2,
        "非西语裔白人 Non-Hispanic White": 3,
        "非西语裔黑人 Non-Hispanic Black": 4,
        "其他种族 Other Race": 5,
    },
    "EDUCATION": {  # 1/2/3
        "高中以下 Less than High School": 1,
        "高中 High School": 2,
        "大学及以上 College or Above": 3,
    },
    # 下面四项：1=有(Yes), 2=没有(No)
    "ACTIVITY": {"有（Yes）": 1, "没有（No）": 2},
    "SMOKING":  {"有（Yes）": 1, "没有（No）": 2},
    "DIABETES": {"有（Yes）": 1, "没有（No）": 2},
    "CANCER":   {"有（Yes）": 1, "没有（No）": 2},
}

# ===================== 工具函数 =====================
@st.cache_resource
def load_pickle(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

def map_labels_to_codes(df: pd.DataFrame, feature_names):
    """把下拉/文字标签映射为数字编码；数字保持原值"""
    X = df[feature_names].copy()
    for col in feature_names:
        if col in CHOICES:
            mapping = CHOICES[col]
            X[col] = X[col].apply(lambda v: mapping.get(v, v))
        X[col] = pd.to_numeric(X[col], errors="ignore")
    return X

def apply_scaler(X: pd.DataFrame, scaler):
    """仅对 AGE/PIR/BMI 使用训练时的 StandardScaler 进行 transform"""
    cols = [c for c in ["AGE", "PIR", "BMI"] if c in X.columns]
    if scaler is not None and cols:
        X.loc[:, cols] = scaler.transform(X[cols])
    return X

def predict_ann(model, X, threshold=0.5):
    """返回 (pred, proba)。优先 predict_proba；否则 decision_function+sigmoid；再不行只有 pred。"""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= threshold).astype(int)
        return pd.Series(pred, index=X.index), pd.Series(proba, index=X.index)
    if hasattr(model, "decision_function"):
        score = model.decision_function(X)
        proba = 1 / (1 + np.exp(-score))
        pred = (proba >= threshold).astype(int)
        return pd.Series(pred, index=X.index), pd.Series(proba, index=X.index)
    pred = model.predict(X)
    return pd.Series(pred, index=X.index), None

def pred_to_text(p: int) -> str:
    return "未患病 (No Arthritis)" if int(p) == 0 else "患病 (Arthritis)"

# ===================== 页面基础设置 + 自定义样式 =====================
st.set_page_config(page_title="基于人工神经网络的关节炎风险预测", page_icon="🧠", layout="wide")
# 简单美化（柔和主题 + 卡片）
st.markdown("""
<style>
/* 背景与基础字体 */
.stApp { background: radial-gradient(1200px 800px at 20% -10%, #f7f9ff 0%, #ffffff 60%); }
html, body, [class*="css"] { font-family: "Inter", system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "PingFang SC","Microsoft Yahei", sans-serif; }

/* 标题样式 */
h1 { font-weight: 800; letter-spacing: .5px; }

/* 卡片容器 */
.card {
  padding: 18px 20px; border-radius: 16px; border: 1px solid #e9eefb;
  background: #fff; box-shadow: 0 6px 24px rgba(30, 60, 120, 0.07);
}

/* 结果徽章 */
.badge {
  display:inline-block; padding: 6px 12px; border-radius: 999px;
  background: #eef4ff; color: #1d4ed8; font-weight: 700;
}

/* 概率条容器 */
.prog-wrap { padding: 10px 14px; border-radius: 12px; background:#f7fafc; border:1px solid #ebeff5; }

/* 主按钮圆角 */
.stButton>button {
  border-radius: 12px; padding: 10px 18px; font-weight:700;
}

/* 选择框 & 输入框圆角 */
.stSelectbox, .stNumberInput, .stFileUploader {
  border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 基于人工神经网络的关节炎风险预测")

# 加载模型与 scaler
model = load_pickle(MODEL_PATH)
if model is None:
    st.error(f"找不到 ANN 模型：{MODEL_PATH}")
    st.stop()

scaler = load_pickle(SCALER_PATH)
if scaler is None:
    st.warning("未检测到 ann_scaler.pkl：将使用**未缩放**的 AGE/PIR/BMI 进行预测；"
               "这可能与训练时分布不完全一致。")

# 侧边栏
with st.sidebar:
    st.header("设置 Settings")
    threshold = st.slider("正类阈值 Threshold", 0.0, 1.0, 0.5, 0.01)
    st.caption("说明：本页仅使用 ANN 模型；AGE/PIR/BMI 使用训练时保存的 StandardScaler 标准化。")

tab1, tab2 = st.tabs(["单样本预测 Single Case", "批量CSV预测 Batch CSV"])

# =============== 单样本 ===============
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("表单输入 · Inputs")

    # 两列布局：左侧 5 项，右侧 5 项
    left_cols = ["GENDER","AGE","RACE","PIR","EDUCATION"]
    right_cols= ["BMI","ACTIVITY","SMOKING","DIABETES","CANCER"]

    col1, col2 = st.columns(2)
    inputs = {}

    with col1:
        for col in left_cols:
            label = DISPLAY.get(col, col)
            if col in CHOICES:
                pick = st.selectbox(label, list(CHOICES[col].keys()), index=0)
                inputs[col] = CHOICES[col][pick]
            else:
                if col == "AGE":
                    inputs[col] = st.number_input(label, value=50.0, step=1.0)
                elif col == "PIR":
                    inputs[col] = st.number_input(label, min_value=0.0, max_value=5.0, value=2.0, step=0.1)
                else:
                    inputs[col] = st.number_input(label, value=0.0, step=0.1)

    with col2:
        for col in right_cols:
            label = DISPLAY.get(col, col)
            if col in CHOICES:
                pick = st.selectbox(label, list(CHOICES[col].keys()), index=0)
                inputs[col] = CHOICES[col][pick]
            else:
                if col == "BMI":
                    inputs[col] = st.number_input(label, value=24.0, step=0.1)
                else:
                    inputs[col] = st.number_input(label, value=0.0, step=0.1)

    go = st.button("预测 Predict", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    if go:
        x = pd.DataFrame([inputs], columns=FEATURES)
        X0 = map_labels_to_codes(x, FEATURES)
        X = apply_scaler(X0.copy(), scaler)

        y_pred, y_proba = predict_ann(model, X, threshold=threshold)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("结果 · Result")

        pred_label_int = int(y_pred.iloc[0])
        label_text = pred_to_text(pred_label_int)
        st.markdown(
            f'**分类结果 Classification Result:** '
            f'<span class="badge">{pred_label_int} · {label_text}</span>',
            unsafe_allow_html=True
        )

        if y_proba is not None:
            p = float(y_proba.iloc[0])
            st.markdown('<div class="prog-wrap">', unsafe_allow_html=True)
            st.write(f"正类概率 Positive Class Probability：**{p:.4f}**")
            st.progress(int(p*100))
            st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("怎么看“正类概率”？About the probability", expanded=False):
            st.write(
                "“正类概率”表示样本属于**正类（标签=1）**的可能性。当它 **≥ 阈值** 时判定为正类，否则为负类。"
                "概率来自神经网络的概率输出（或由决策函数经 sigmoid 近似得到），并受输入是否与训练分布一致影响。"
            )
        st.markdown('</div>', unsafe_allow_html=True)

# =============== 批量 CSV ===============
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("批量预测 · Batch Inference (CSV)")
    st.caption("CSV 至少包含以下列（顺序不限）/ Columns required (any order):")
    st.code(", ".join(FEATURES))
    up = st.file_uploader("选择 CSV / Upload CSV", type=["csv"])
    st.markdown('</div>', unsafe_allow_html=True)

    if up is not None:
        df_raw = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df_raw.columns]
        if missing:
            st.error(f"缺少必要列 Missing columns: {missing}")
        else:
            X0 = map_labels_to_codes(df_raw, FEATURES)
            X = apply_scaler(X0.copy(), scaler)

            y_pred, y_proba = predict_ann(model, X, threshold=threshold)

            out = df_raw.copy()
            out["pred"] = y_pred.values
            # 追加“易懂文字标签列”
            out["pred_label"] = out["pred"].apply(lambda v: pred_to_text(int(v)))
            if y_proba is not None:
                out["proba"] = y_proba.values

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.success(f"完成！共预测 {len(out)} 行 · Done! {len(out)} rows predicted.")
            st.dataframe(out.head(20), use_container_width=True)
            st.download_button(
                "下载结果 CSV · Download",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="pred_results_ann.csv",
                mime="text/csv"
            )
            st.markdown('</div>', unsafe_allow_html=True)


