
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(
    page_title="Crop Yield Prediction | SmartFarm",
    page_icon="🌱",
    layout="wide"
)

# --------------------------------------------------
# 1. Generate reproducible synthetic agricultural data
# --------------------------------------------------

@st.cache_data
def generate_dataset(n=2400):

    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "Season": np.repeat(np.arange(8), n // 8),
        "Crop": rng.choice(
            ["Tomato", "Cucumber", "Lettuce"], n
        ),
        "Soil": rng.choice(
            ["Clay", "Loam", "Sandy"], n
        ),
        "Temperature": rng.uniform(22, 36, n),
        "Moisture": rng.uniform(15, 45, n),
        "Rainfall": rng.uniform(0, 180, n),
        "Irrigation": rng.uniform(0, 200, n),
        "Disease": rng.uniform(0, 30, n)
    })

    # Illustrative yield assumptions, not field measurements
    base_yield = df["Crop"].map({
        "Tomato": 5.0,
        "Cucumber": 6.0,
        "Lettuce": 2.5
    })

    soil_factor = df["Soil"].map({
        "Clay": 0.90,
        "Loam": 1.00,
        "Sandy": 0.85
    })

    temperature_factor = np.exp(
        -((df["Temperature"] - 28) / 10) ** 2
    )

    moisture_factor = np.exp(
        -((df["Moisture"] - 30) / 16) ** 2
    )

    water = df["Rainfall"] + df["Irrigation"]

    water_factor = np.exp(
        -((water - 180) / 160) ** 2
    )

    disease_factor = 1 - df["Disease"] / 100

    seasonal_effect = rng.normal(0, 0.12, 8)

    df["Yield_kg_m2"] = np.maximum(
        0,
        base_yield
        * soil_factor
        * temperature_factor
        * moisture_factor
        * water_factor
        * disease_factor
        + seasonal_effect[df["Season"].to_numpy()]
        + rng.normal(0, 0.20, n)
    ).round(3)

    return df


# --------------------------------------------------
# 2. Train and evaluate the Random Forest model
# --------------------------------------------------

FEATURES = [
    "Crop",
    "Soil",
    "Temperature",
    "Moisture",
    "Rainfall",
    "Irrigation",
    "Disease"
]


@st.cache_resource
def train_model():

    df = generate_dataset()

    # Separate simulated seasons to avoid mixing
    # training, calibration and testing observations.
    train = df[df["Season"] < 6].copy()
    calibration = df[df["Season"] == 6].copy()
    test = df[df["Season"] == 7].copy()

    X_train = train[FEATURES]
    y_train = train["Yield_kg_m2"]

    X_test = test[FEATURES]
    y_test = test["Yield_kg_m2"]

    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["Crop", "Soil"]
        )
    ], remainder="passthrough")

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("regression", RandomForestRegressor(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=2
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Baseline: median training yield for each crop
    crop_medians = train.groupby(
        "Crop"
    )["Yield_kg_m2"].median()

    baseline = test["Crop"].map(crop_medians)

    # Independent calibration for uncertainty intervals
    calibration_predictions = model.predict(
        calibration[FEATURES]
    )

    residuals = np.abs(
        calibration["Yield_kg_m2"].to_numpy()
        - calibration_predictions
    )

    rank = min(
        len(residuals),
        int(np.ceil((len(residuals) + 1) * 0.90))
    )

    interval = np.sort(residuals)[rank - 1]

    coverage = np.mean(
        np.abs(y_test.to_numpy() - predictions)
        <= interval
    )

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),
        "R2": r2_score(y_test, predictions),
        "Baseline MAE": mean_absolute_error(
            y_test, baseline
        ),
        "Coverage": coverage
    }

    results = test.copy()
    results["Predicted_Yield"] = predictions
    results["Absolute_Error"] = np.abs(
        y_test - predictions
    )

    return model, metrics, results, interval


model, metrics, results, interval = train_model()

dataset = generate_dataset()


# --------------------------------------------------
# 3. Dashboard
# --------------------------------------------------

st.title("🌱 Crop Yield Prediction")

st.markdown(
    "Estimate harvest quantities using "
    "Random Forest regression."
)

st.warning(
    "Educational prototype trained on synthetic data. "
    "Predictions are not validated agricultural forecasts."
)

prediction_tab, evaluation_tab, data_tab = st.tabs([
    "Yield Prediction",
    "Model Evaluation",
    "Dataset Explorer"
])


# --------------------------------------------------
# 4. Prediction interface
# --------------------------------------------------

with prediction_tab:

    st.subheader("Crop and field conditions")

    st.caption(
        "Environmental inputs represent illustrative "
        "averages or totals over the first 30 days "
        "of the growing cycle."
    )

    with st.form("yield_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            crop = st.selectbox(
                "Crop type",
                ["Tomato", "Cucumber", "Lettuce"]
            )

            soil = st.selectbox(
                "Soil type",
                ["Clay", "Loam", "Sandy"]
            )

            area = st.number_input(
                "Cultivated area (m²)",
                min_value=1.0,
                max_value=10000.0,
                value=100.0
            )

        with col2:

            temperature = st.slider(
                "Mean temperature (°C)",
                22.0, 36.0, 28.0
            )

            moisture = st.slider(
                "Mean soil moisture (%)",
                15.0, 45.0, 30.0
            )

            rainfall = st.slider(
                "Cumulative rainfall (mm)",
                0.0, 180.0, 80.0
            )

        with col3:

            irrigation = st.slider(
                "Cumulative irrigation (mm)",
                0.0, 200.0, 100.0
            )

            disease = st.slider(
                "Manually observed disease damage (%)",
                0.0, 30.0, 5.0
            )

        submitted = st.form_submit_button(
            "Predict harvest",
            type="primary"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Crop": crop,
            "Soil": soil,
            "Temperature": temperature,
            "Moisture": moisture,
            "Rainfall": rainfall,
            "Irrigation": irrigation,
            "Disease": disease
        }])

        density = float(model.predict(input_data)[0])

        predicted_yield = density * area

        lower = max(0, density - interval) * area
        upper = (density + interval) * area

        st.divider()
        st.subheader("Estimated harvest")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted total harvest",
            f"{predicted_yield:,.1f} kg"
        )

        c2.metric(
            "Yield per square metre",
            f"{density:.2f} kg/m²"
        )

        c3.metric(
            "Cultivated area",
            f"{area:,.0f} m²"
        )

        st.info(
            f"Estimated prediction interval: "
            f"{lower:,.1f} – {upper:,.1f} kg"
        )

        st.caption(
            "Nominal 90% interval calibrated on synthetic "
            "data. Real-world coverage is unknown."
        )

        forecast = pd.DataFrame({
            "Estimate": [
                "Lower estimate",
                "Predicted harvest",
                "Upper estimate"
            ],
            "Harvest (kg)": [
                lower,
                predicted_yield,
                upper
            ]
        })

        fig = px.bar(
            forecast,
            x="Estimate",
            y="Harvest (kg)",
            color="Estimate",
            color_discrete_sequence=[
                "#94a3b8", "#26734d", "#94a3b8"
            ],
            text_auto=".1f"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Management recommendation")

        st.write(
            f"Use the estimated {lower:,.1f}–"
            f"{upper:,.1f} kg range as an illustrative "
            "input for storage, labour and transportation "
            "planning. Confirm estimates using actual "
            "crop inspections and harvest records."
        )


# --------------------------------------------------
# 5. Model evaluation
# --------------------------------------------------

with evaluation_tab:

    st.subheader("Random Forest performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{metrics['MAE']:.3f}")
    c2.metric("RMSE", f"{metrics['RMSE']:.3f}")
    c3.metric("R² Score", f"{metrics['R2']:.3f}")
    c4.metric(
        "Interval coverage",
        f"{metrics['Coverage']:.1%}"
    )

    st.caption(
        "MAE and RMSE are measured in kg/m². "
        "All results are from the synthetic test season."
    )

    comparison = pd.DataFrame({
        "Model": [
            "Crop median baseline",
            "Random Forest"
        ],
        "MAE": [
            metrics["Baseline MAE"],
            metrics["MAE"]
        ]
    })

    st.subheader("Baseline comparison")

    st.plotly_chart(
        px.bar(
            comparison,
            x="Model",
            y="MAE",
            color="Model",
            text_auto=".3f"
        ),
        use_container_width=True
    )

    st.subheader("Actual vs predicted crop yield")

    fig = px.scatter(
        results,
        x="Yield_kg_m2",
        y="Predicted_Yield",
        color="Crop",
        labels={
            "Yield_kg_m2": "Actual simulated yield (kg/m²)",
            "Predicted_Yield": "Predicted yield (kg/m²)"
        }
    )

    limit = max(
        results["Yield_kg_m2"].max(),
        results["Predicted_Yield"].max()
    )

    fig.add_shape(
        type="line",
        x0=0, y0=0,
        x1=limit, y1=limit,
        line=dict(dash="dash", color="gray")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Feature importance")

    pipeline = model.named_steps["preprocessing"]
    regressor = model.named_steps["regression"]

    importance = pd.DataFrame({
        "Feature": pipeline.get_feature_names_out(),
        "Importance": regressor.feature_importances_
    }).sort_values("Importance")

    st.plotly_chart(
        px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h"
        ),
        use_container_width=True
    )

    st.caption(
        "Feature importance describes model behaviour. "
        "It does not establish causal relationships."
    )

    st.download_button(
        "Download test results",
        results.to_csv(index=False),
        file_name="smartfarm_yield_results.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 6. Dataset explorer
# --------------------------------------------------

with data_tab:

    st.subheader("Synthetic agricultural dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training records", 1800)
    c2.metric("Calibration records", 300)
    c3.metric("Testing records", 300)

    st.dataframe(
        dataset,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Descriptive statistics")

    st.dataframe(
        dataset.describe(),
        use_container_width=True
    )

    st.subheader("Yield distribution by crop")

    st.plotly_chart(
        px.box(
            dataset,
            x="Crop",
            y="Yield_kg_m2",
            color="Crop"
        ),
        use_container_width=True
    )

    st.download_button(
        "Download agricultural dataset",
        dataset.to_csv(index=False),
        file_name="smartfarm_synthetic_yield.csv",
        mime="text/csv"
    )
