from pathlib import Path
from io import BytesIO
import streamlit as st
import torch
import pandas as pd
import plotly.express as px

from PIL import Image, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

st.set_page_config(
    page_title="Crop Disease Detection | SmartFarm",
    page_icon="🍃",
    layout="wide"
)

MODEL_ID = "neghani/plantvillage-mobilenetv2"
REVISION = "v1.0"
REVIEW_THRESHOLD = 0.85


@st.cache_resource
def load_model():

    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        trust_remote_code=False
    )

    model = AutoModelForImageClassification.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        use_safetensors=True,
        trust_remote_code=False
    )

    model.eval()

    return processor, model


def format_label(label):
    return label.replace("___", " — ").replace("_", " ")


def classify_image(image, processor, model):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    scores, indices = torch.topk(probabilities, k=3)

    predictions = []

    for score, index in zip(scores, indices):

        predictions.append({
            "Class": format_label(
                model.config.id2label[index.item()]
            ),
            "Score": float(score.item())
        })

    return pd.DataFrame(predictions)


st.title("🍃 Crop Disease Detection")

st.markdown(
    "Identify possible crop diseases using a "
    "MobileNetV2 convolutional neural network."
)

st.warning(
    "Educational prototype. Predictions are not confirmed "
    "diagnoses. Field inspection is required before "
    "any agricultural treatment."
)

detection_tab, methodology_tab = st.tabs([
    "Disease Detection",
    "Model & Methodology"
])



with detection_tab:

    st.subheader("Select a crop photograph")

    sample_dir = (
        Path(__file__).resolve().parent.parent
        / "assets"
        / "samples"
    )

    samples = {
        "Healthy tomato": "tomato_healthy.jpg",
        "Tomato early blight": "tomato_early_blight.jpg",
        "Tomato late blight": "tomato_late_blight.jpg"
    }

    source = st.radio(
        "Image source",
        ["Use demonstration sample", "Upload your own image"],
        horizontal=True
    )

    uploaded_file = None
    image_caption = "Uploaded crop photograph"

    if source == "Use demonstration sample":

        selected_sample = st.selectbox(
            "Choose a demonstration image",
            list(samples.keys())
        )

        sample_path = sample_dir / samples[selected_sample]

        if sample_path.exists():

            uploaded_file = BytesIO(
                sample_path.read_bytes()
            )

            image_caption = selected_sample

            st.caption(
                "Source: PlantVillage Dataset — "
                "CC BY-SA 3.0. "
                "Demonstration sample only."
            )

            st.caption(
                "This photograph may overlap with "
                "the model's training data."
            )

        else:

            st.error(
                f"Sample image not found: {sample_path.name}"
            )

    else:

        uploaded_file = st.file_uploader(
            "Upload a clear photograph of a crop leaf",
            type=["jpg", "jpeg", "png", "webp"]
        )

    if uploaded_file is not None:

        try:

            uploaded_file.seek(0, 2)
            file_size = uploaded_file.tell()
            uploaded_file.seek(0)

            if file_size > 10 * 1024 * 1024:
                st.error("Please upload an image below 10 MB.")
                st.stop()

            image = Image.open(uploaded_file)

            if image.width * image.height > 25000000:
                st.error("Image resolution is too large.")
                st.stop()

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

        except Exception:

            st.error("Unable to read the selected image.")
            st.stop()



        left, right = st.columns(2)

        with left:

            st.image(
                image,
                caption=image_caption,
                use_container_width=True
            )

        with right:

            st.subheader("AI analysis")

            if st.button(
                "Analyse crop",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Loading CNN and analysing image..."
                    ):

                        processor, model = load_model()

                        results = classify_image(
                            image,
                            processor,
                            model
                        )

                except Exception as error:

                    st.error(
                        f"Unable to load or run model: {error}"
                    )

                    st.stop()

                best = results.iloc[0]

                predicted_class = best["Class"]
                confidence = best["Score"]

                st.metric(
                    "Top model score",
                    f"{confidence:.1%}"
                )

                if confidence < REVIEW_THRESHOLD:

                    st.warning(
                        "Uncertain prediction. Manual "
                        "inspection is required."
                    )

                    st.write(
                        f"Top candidate: {predicted_class}"
                    )

                elif "healthy" in predicted_class.lower():

                    st.info(
                        f"Model prediction: {predicted_class}"
                    )

                    st.caption(
                        "A healthy prediction does not "
                        "rule out disease."
                    )

                else:

                    st.warning(
                        f"Suspected condition: {predicted_class}"
                    )

                st.subheader("Top three predictions")

                results["Score (%)"] = (
                    results["Score"] * 100
                )

                fig = px.bar(
                    results,
                    x="Score (%)",
                    y="Class",
                    orientation="h",
                    text_auto=".1f",
                    color_discrete_sequence=["#26734d"]
                )

                fig.update_layout(
                    xaxis_range=[0, 100],
                    yaxis=dict(autorange="reversed"),
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Recommended action")

                st.write(
                    "Confirm the crop type and inspect the "
                    "affected plant. Seek agricultural "
                    "expert advice before applying treatment."
                )

                st.caption(
                    "Softmax scores are not calibrated "
                    "probabilities of diagnostic correctness. "
                    "High scores can still be incorrect."
                )


with methodology_tab:

    st.subheader("Model architecture")

    c1, c2, c3 = st.columns(3)

    c1.metric("Architecture", "MobileNetV2")
    c2.metric("Classes", 38)
    c3.metric("Crop types", 14)

    st.markdown("""
    ### Processing workflow

    1. Upload a photograph of a crop leaf.
    2. Resize and normalise the image using the model processor.
    3. Extract visual features through convolutional layers.
    4. Generate classification scores.
    5. Apply a manual-review threshold.
    6. Present predictions for human assessment.

    ### Limitations

    - Controlled training photographs differ from field images.
    - Unseen diseases may be incorrectly classified.
    - High model scores do not guarantee correct diagnoses.
    - Multiple diseases on one leaf may not be recognised.
    - No automatic pesticide application is permitted.

    ### Model attribution

    This prototype integrates a third-party MobileNetV2 model
    fine-tuned on PlantVillage images. The model was not
    independently trained by SmartFarm.

    - [Model repository](https://huggingface.co/neghani/plantvillage-mobilenetv2)
    - [PlantVillage dataset](https://huggingface.co/datasets/mohanty/PlantVillage)
    - [Mohanty et al. (2016)](https://doi.org/10.3389/fpls.2016.01419)

    The 85% review threshold is an illustrative safety
    policy, not a validated agricultural decision threshold.
    Independent field evaluation remains necessary.
    """)
