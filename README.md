# Data Sentinel (Streamlit)

No-code ML pipeline: upload data, clean, select features, train and compare models, predict.
A vertical step bar on the right guides you; each step has a short "Learn" panel (idea, key lines of code, quick quiz).

## Files
- `app.py`: Streamlit interface only (layout, widgets, charts, learning panels)
- `ml_pipeline.py`: all machine-learning code, no Streamlit (cleaning, encoding, feature scores, models, metrics, export).
  You can import it in a notebook: `import ml_pipeline as ml`
- `requirements.txt`
- `.streamlit/config.toml`: purple theme colour and turns off Streamlit magic (keep this folder next to app.py)

## Run
    python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Theme: Streamlit menu (top-right) > Settings > Theme.
Deploy: push the folder to GitHub, then Streamlit Community Cloud (main file: app.py).

## Look and feel
- Animated logo and pipeline illustration on the home screen
- 🌙 Glass theme toggle in the step bar (dark, translucent cards)
