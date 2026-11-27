
# SmartFarm AI

An academic hybrid AI-powered agricultural decision
support prototype developed for CS6226 — Artificial
Intelligence and Machine Learning.

## Live Application

https://cs6226-smartfarm-ai.streamlit.app/

## Features

- Intelligent irrigation using Random Forest regression
- Crop yield prediction using Random Forest regression
- Crop disease detection using a pretrained MobileNetV2 CNN
- Rule-based irrigation safety agent
- Human-in-the-loop farmer approval
- Model evaluation and baseline comparisons
- Prediction uncertainty intervals
- Agricultural dataset exploration
- Interactive Streamlit dashboard

## Recorded Development Results

| Model | Metric | Result |
|---|---|---:|
| Irrigation | MAE (percentage points) | 1.28 |
| Irrigation baseline | MAE (percentage points) | 3.63 |
| Crop yield | MAE (kg/m²) | 0.302 |
| Crop yield | RMSE (kg/m²) | 0.401 |
| Crop yield | R² | 0.849 |
| Crop yield baseline | MAE (kg/m²) | 0.625 |

Regression results were obtained using synthetic data.
They do not establish real-world agricultural accuracy.

The original irrigation and safety test suite passed
9 of 9 automated tests. Three labelled PlantVillage
photographs were also successfully classified during
manual functionality testing.

These image tests are not independent CNN validation.

## Technology Stack

- Python 3.13
- Streamlit
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Pandas
- NumPy
- Plotly

## Run Locally

Create a virtual environment:

    py -3.13 -m venv .venv

Install dependencies:

    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

Run automated tests:

    .\.venv\Scripts\python.exe -m pytest -q

Launch the application:

    .\.venv\Scripts\python.exe -m streamlit run app.py

## Limitations

This is an educational proof of concept.

The regression models use synthetic agricultural data.
The disease detection module integrates a third-party
pretrained CNN rather than a model independently trained
by SmartFarm.

No physical equipment is controlled. Farmer decisions
are simulated and session-based.

Independent field validation is necessary before any
real-world deployment.

## Model and Dataset Attribution

CNN:
https://huggingface.co/neghani/plantvillage-mobilenetv2

PlantVillage Dataset (CC BY-SA 3.0):
https://github.com/spMohanty/PlantVillage-Dataset

Demonstration image provenance is documented in
assets/samples/SOURCES.md.

## Academic References

- Breiman (2001). Random Forests.
  https://doi.org/10.1023/A:1010933404324

- Liakos et al. (2018). Machine Learning in Agriculture.
  https://doi.org/10.3390/s18082674

- Mohanty et al. (2016). Using Deep Learning for
  Image-Based Plant Disease Detection.
  https://doi.org/10.3389/fpls.2016.01419

- Allen et al. (1998). FAO-56 Crop Evapotranspiration.
  Proposed future evaluation baseline, not implemented.

- NIST (2023). AI Risk Management Framework.
  https://doi.org/10.6028/NIST.AI.100-1
