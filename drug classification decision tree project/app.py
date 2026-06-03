import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

try:
    import plotly.express as px  # type: ignore[import]
except ImportError:
    px = None

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Drug Classification System",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.main {
    padding: 1rem;
}

.stMetric {
    border-radius: 10px;
    padding: 10px;
    background-color: #f0f2f6;
}

.title-text {
    text-align:center;
    color:#1f77b4;
}

.prediction-box {
    padding:20px;
    border-radius:15px;
    background-color:#e8f5e9;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("drug_classifier.pkl")

model = load_model()

# =====================================================
# MANUAL ENCODING
# =====================================================

SEX_MAP = {
    "F": 0,
    "M": 1
}

BP_MAP = {
    "HIGH": 0,
    "LOW": 1,
    "NORMAL": 2
}

CHOLESTEROL_MAP = {
    "HIGH": 0,
    "NORMAL": 1
}

DRUG_MAP = {
    0: "drugA",
    1: "drugB",
    2: "drugC",
    3: "drugX",
    4: "drugY"
}

# =====================================================
# HEADER
# =====================================================

st.markdown(
    "<h1 class='title-text'>💊 AI Drug Classification System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    ### Decision Tree Machine Learning Application

    Features:
    - Hyperparameter Tuned Decision Tree
    - Probability Prediction
    - Feature Analysis
    - Real-time Inference
    - AI-Powered Drug Classification
    """
)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/4320/4320371.png",
    width=120
)

st.sidebar.title("Patient Information")

age = st.sidebar.slider(
    "Age",
    15,
    80,
    35
)

sex = st.sidebar.selectbox(
    "Gender",
    ["F", "M"]
)

bp = st.sidebar.selectbox(
    "Blood Pressure",
    ["HIGH", "NORMAL", "LOW"]
)

cholesterol = st.sidebar.selectbox(
    "Cholesterol",
    ["HIGH", "NORMAL"]
)

na_to_k = st.sidebar.slider(
    "Na_to_K Ratio",
    5.0,
    40.0,
    15.0
)

# =====================================================
# ENCODING
# =====================================================

sex_encoded = SEX_MAP[sex]
bp_encoded = BP_MAP[bp]
chol_encoded = CHOLESTEROL_MAP[cholesterol]

# =====================================================
# INPUT DATAFRAME
# =====================================================

input_df = pd.DataFrame({
    "Age": [age],
    "Sex": [sex_encoded],
    "BP": [bp_encoded],
    "Cholesterol": [chol_encoded],
    "Na_to_K": [na_to_k]
})

# =====================================================
# DISPLAY INPUTS
# =====================================================

st.subheader("Patient Data")

st.dataframe(
    input_df,
    use_container_width=True
)

# =====================================================
# PREDICTION
# =====================================================

if st.button("🔍 Predict Drug", use_container_width=True):

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    confidence = np.max(probabilities)

    drug_name = DRUG_MAP.get(
        prediction,
        f"Drug Class {prediction}"
    )

    st.success(
        f"Recommended Drug: {drug_name}"
    )

    col1,col2,col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Drug",
            drug_name
        )

    with col2:
        st.metric(
            "Confidence",
            f"{confidence*100:.2f}%"
        )

    with col3:
        st.metric(
            "Timestamp",
            datetime.now().strftime("%H:%M:%S")
        )

    # =================================================
    # PROBABILITY CHART
    # =================================================

    prob_df = pd.DataFrame({
        "Drug": list(DRUG_MAP.values()),
        "Probability": probabilities
    })

    fig = px.bar(
        prob_df,
        x="Drug",
        y="Probability",
        title="Prediction Probabilities"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.divider()

st.subheader("Feature Importance")

try:

    importance_df = pd.DataFrame({
        "Feature": [
            "Age",
            "Sex",
            "BP",
            "Cholesterol",
            "Na_to_K"
        ],
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    fig2 = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Decision Tree Feature Importance"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

except:
    st.info(
        "Feature importance unavailable."
    )

# =====================================================
# MODEL INFORMATION
# =====================================================

st.divider()

st.subheader("Model Information")

st.write(
"""
**Algorithm:** Decision Tree Classifier

**Criterion:** Entropy

**Hyperparameter Tuning:** GridSearchCV

**Validation:** Stratified K-Fold Cross Validation

**Target Classes:**
- drugA
- drugB
- drugC
- drugX
- drugY

**Most Important Feature:** Na_to_K
"""
)

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Developed using Scikit-Learn, Streamlit, Plotly and Decision Tree Machine Learning"
)