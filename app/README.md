# REBOUND Pit Wall

The app replays committed pit-stop results. It does not train a model or score a season.

## Run locally

Use Python 3.12 from the repository root:

```powershell
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\Activate.ps1
python -m pip install -r app\requirements.txt
streamlit run app\streamlit_app.py
```

The deployed app uses the committed files in `app/data/`. Only the "Try it yourself" page loads the frozen Huber ridge weights in `models/final/HuberRidge/`.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Select **Create app**, then choose the `Sanjai-Quest/Rebound_F1` repository and the `main` branch.
4. Set the main file path to `app/streamlit_app.py`.
5. Open **Advanced settings**, choose Python `3.12`, and leave secrets empty.
6. Select **Deploy**. The app dependencies are in `app/requirements.txt`, beside the entry point.
7. When Streamlit Cloud gives you the public URL, replace `TBD after deploy` in the root README with that URL.
