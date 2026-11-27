# SmartFarm AI — educational proof of concept

A supplementary conceptual-design demonstration. This is not a real irrigation controller, and no farm data or equipment is connected. All scenario values and training targets are synthetic. Crop disease recognition and yield prediction are planned only, not simulated as fake model outputs.

## Run locally (Windows PowerShell, Python 3.11 or 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use `py -3.11` instead if Python 3.12 is not installed. No API keys are required.

## What to try

1. Analyse the default 26% moisture scenario; review predicted moisture for seven water-depth options. Try 22% moisture to see a conservative manual-review outcome.
2. Set the forecast rainfall to 9 mm or sensor age to 3 hours, then analyse again. Advice should be escalated or blocked respectively.
3. Record a farmer review and export the session decision log.
4. Open Model evaluation to inspect real calculations on the synthetic holdout and download the generated data.

## Model and limitations

Random Forest estimates next-day moisture from simulated current conditions and candidate irrigation depth. The training/calibration/test split holds out complete synthetic fields (21/4/5). The reference is persistence (current moisture), not a full FAO-56 implementation. The 90% nominal calibration residual band is assessed on synthetic holdout fields; real calibration and causal validity are unknown. Thresholds, water depths and the simulator are illustrative. No live actions occur. Session logs reset when the session ends. A modification is a request for manual review, not a validated action.

## Deploy

Publish this directory to a GitHub repository with `app.py` and `requirements.txt` at its root. Go to https://share.streamlit.io/, connect GitHub and choose Create app. Choose the repository, main branch, `app.py` and Python 3.12 (Advanced settings if available). Deploy and test the resulting URL in a private browser window before sharing. See https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy. Do not upload your report, student IDs, passwords or keys. Check anonymous assessment and AI-assistance rules before sharing a personal repository URL.

## References

- Breiman (2001), Random forests. https://doi.org/10.1023/A:1010933404324
- Allen et al. (1998), FAO-56. https://www.fao.org/4/X0490E/x0490e00.htm (proposed future comparison, not implemented)
- NIST (2023), AI Risk Management Framework. https://doi.org/10.6028/NIST.AI.100-1
