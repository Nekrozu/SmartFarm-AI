
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="SmartFarm AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 1. Interface styling
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(
        120deg, #12372A, #26734D
    );
    padding: 36px;
    border-radius: 16px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    font-size: 46px;
    color: white;
    margin-bottom: 5px;
}

.hero p {
    color: #D9EDE2;
    font-size: 17px;
    line-height: 1.6;
}

.hero-label {
    color: #B8E4CB;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 2px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(120, 140, 130, 0.25);
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. Sidebar
# ==========================================

with st.sidebar:

    st.title("🌱 SmartFarm")

    st.caption(
        "Intelligent Agriculture Platform"
    )

    st.divider()

    st.markdown("**Hybrid AI Decision Support**")

    st.success("Prototype available")

    st.caption(
        "Version 3.0 | Academic Proof of Concept"
    )

    st.divider()

    st.markdown("**Technology stack**")

    st.write("Random Forest")
    st.write("MobileNetV2 CNN")
    st.write("Rule-based intelligent agents")
    st.write("Streamlit")

    st.divider()

    st.caption(
        "Simulated agricultural environment. "
        "No physical farming equipment is controlled."
    )


# ==========================================
# 3. Hero section
# ==========================================

st.markdown("""
<div class="hero">

<div class="hero-label">
INTELLIGENT AGRICULTURE • HYBRID AI
</div>

<h1>SmartFarm AI</h1>

<p>
Transforming agricultural operations through
machine learning, computer vision and
intelligent decision support.
</p>

<p>
Monitor smarter. Predict earlier.
Make informed farming decisions.
</p>

</div>
""", unsafe_allow_html=True)

st.info(
    "Academic proof of concept — agricultural predictions "
    "use simulated data, while disease recognition uses "
    "a third-party pretrained CNN. "
    "All recommendations require human judgement.",
    icon="ℹ️"
)


# ==========================================
# 4. Platform overview
# ==========================================

st.subheader("Platform Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("AI Models", "3")
c2.metric("AI Approaches", "3")
c3.metric("Disease Classes", "38")
c4.metric("Core Automated Tests", "9/9")

st.caption(
    "Automated test count refers to the original "
    "irrigation and safety test suite."
)

st.divider()


# ==========================================
# 5. AI modules
# ==========================================

st.subheader("Intelligent Farming Modules")

st.write(
    "Select a module to explore SmartFarm's "
    "decision-support capabilities."
)

col1, col2, col3 = st.columns(3)

with col1:

    with st.container(border=True):

        st.header("💧")
        st.subheader("Intelligent Irrigation")

        st.caption("Random Forest + Rule-Based Agent")

        st.write(
            "Predict future soil moisture, compare "
            "watering scenarios and review irrigation "
            "recommendations."
        )

        st.markdown("""
        - Soil moisture forecasting
        - Irrigation recommendations
        - Sensor validation
        - Farmer approval workflow
        """)

        st.page_link(
            "pages/0_Intelligent_Irrigation.py",
            label="Open Irrigation Module",
            icon="💧"
        )


with col2:

    with st.container(border=True):

        st.header("🌾")
        st.subheader("Crop Yield Prediction")

        st.caption("Random Forest Regression")

        st.write(
            "Estimate crop productivity and future "
            "harvest quantities for agricultural planning."
        )

        st.markdown("""
        - Harvest quantity estimation
        - Prediction intervals
        - Baseline comparison
        - Dataset exploration
        """)

        st.page_link(
            "pages/1_Crop_Yield_Prediction.py",
            label="Open Yield Module",
            icon="🌾"
        )


with col3:

    with st.container(border=True):

        st.header("🍃")
        st.subheader("Crop Disease Detection")

        st.caption("MobileNetV2 CNN")

        st.write(
            "Analyse crop leaf photographs to identify "
            "suspected diseases and support manual inspection."
        )

        st.markdown("""
        - Image classification
        - Top three predictions
        - Uncertainty warnings
        - Human verification
        """)

        st.page_link(
            "pages/2_Crop_Disease_Detection.py",
            label="Open Disease Module",
            icon="🍃"
        )


st.divider()


# ==========================================
# 6. Model performance overview
# ==========================================

st.subheader("AI Performance Overview")

st.caption(
    "Recorded development-run results. "
    "See each module for its current evaluation."
)

left, right = st.columns(2)

with left:

    with st.container(border=True):

        st.subheader("Irrigation Model")

        st.caption(
            "Mean Absolute Error — percentage points"
        )

        irrigation = pd.DataFrame({
            "Model": [
                "Persistence baseline",
                "Random Forest"
            ],
            "MAE": [3.63, 1.28]
        })

        fig = px.bar(
            irrigation,
            x="Model",
            y="MAE",
            color="Model",
            text_auto=".2f",
            color_discrete_sequence=[
                "#94A3B8", "#26734D"
            ]
        )

        fig.update_layout(
            showlegend=False,
            height=320,
            margin=dict(l=10, r=10, t=15, b=10)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Synthetic irrigation test dataset."
        )


with right:

    with st.container(border=True):

        st.subheader("Crop Yield Model")

        st.caption(
            "Mean Absolute Error — kg/m²"
        )

        yield_results = pd.DataFrame({
            "Model": [
                "Crop median baseline",
                "Random Forest"
            ],
            "MAE": [0.625, 0.302]
        })

        fig = px.bar(
            yield_results,
            x="Model",
            y="MAE",
            color="Model",
            text_auto=".3f",
            color_discrete_sequence=[
                "#94A3B8", "#26734D"
            ]
        )

        fig.update_layout(
            showlegend=False,
            height=320,
            margin=dict(l=10, r=10, t=15, b=10)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Synthetic yield test season."
        )

st.warning(
    "These results demonstrate performance within "
    "simulated environments. Independent agricultural "
    "field validation has not been conducted."
)

st.divider()


# ==========================================
# 7. System architecture
# ==========================================

st.subheader("Hybrid AI System Architecture")

st.graphviz_chart("""
digraph SmartFarm {

    rankdir=TB;

    node [
        shape=box,
        style="rounded,filled",
        color="#26734D",
        fillcolor="#EAF4ED",
        fontname="Arial",
        fontsize=12
    ];

    inputs [
        label="Agricultural Inputs\\nSensors, records and images"
    ];

    preprocessing [
        label="Data Processing\\nValidation and representation"
    ];

    irrigation [
        label="Random Forest\\nIrrigation Prediction"
    ];

    yield [
        label="Random Forest\\nYield Prediction"
    ];

    cnn [
        label="MobileNetV2\\nDisease Detection"
    ];

    safety [
        label="Rule-Based Safeguards\\nReview and uncertainty",
        fillcolor="#FFF4DC",
        color="#B58A37"
    ];

    dashboard [
        label="Decision Support Dashboard"
    ];

    farmer [
        label="Human Review\\nApprove, modify or reject",
        fillcolor="#D5EBDD"
    ];

    outcomes [
        label="Farm Actions and Recorded Outcomes"
    ];

    inputs -> preprocessing;

    preprocessing -> irrigation;
    preprocessing -> yield;
    preprocessing -> cnn;

    irrigation -> safety;
    yield -> safety;
    cnn -> safety;

    safety -> dashboard;
    dashboard -> farmer;
    farmer -> outcomes;

    outcomes -> preprocessing [
        style=dashed,
        label="Future evaluation"
    ];

}
""")

st.caption(
    "Conceptual target architecture. The prototype "
    "implements separate prediction modules and "
    "irrigation safety checks; a unified farm database "
    "and automated retraining are not implemented."
)

st.divider()


# ==========================================
# 8. Methodology and responsible AI
# ==========================================

st.subheader("Responsible AI")

a, b, c = st.columns(3)

with a:
    st.markdown("#### 🔍 Explainability")
    st.write(
        "Model metrics, feature importance and "
        "recommendation reasoning support interpretation."
    )

with b:
    st.markdown("#### 🛡️ Safety")
    st.write(
        "Rule-based checks restrict unreliable irrigation "
        "recommendations and flag uncertain predictions."
    )

with c:
    st.markdown("#### 👤 Human Oversight")
    st.write(
        "Farmers retain responsibility for agricultural "
        "decisions. No physical actions are automated."
    )


with st.expander("About this project"):

    st.markdown("""
    ### SmartFarm AI

    An academic proof of concept exploring the application
    of Artificial Intelligence in agricultural operations.

    The application integrates:

    - Traditional machine learning
    - Deep learning and computer vision
    - Rule-based intelligent agents
    - Human-in-the-loop decision support

    ### Academic module

    CS6226 — Artificial Intelligence and Machine Learning

    ### Limitations

    The regression models use synthetic agricultural data.
    The CNN is a third-party pretrained model.
    Independent field testing is required before any
    real-world agricultural deployment.

    ### Selected academic references

    - [Breiman (2001): Random Forests](https://doi.org/10.1023/A:1010933404324)
    - [Liakos et al. (2018): Machine Learning in Agriculture](https://doi.org/10.3390/s18082674)
    - [Mohanty et al. (2016): Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419)
    - [NIST AI Risk Management Framework](https://doi.org/10.6028/NIST.AI.100-1)
    - [Pretrained CNN repository](https://huggingface.co/neghani/plantvillage-mobilenetv2)
    """)

st.divider()

st.caption(
    "SmartFarm AI V3.0 | Academic Research Prototype | 2026"
)
