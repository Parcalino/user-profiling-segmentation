from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = pd.read_csv(BASE / "user_profiles_for_ads.csv")
@st.cache_resource
def load_model():
    return joblib.load(BASE / "user_segmentation_pipeline.joblib")
model = load_model()
features = list(model.feature_names_in_)
st.set_page_config(page_title="User Segmentation", page_icon="👥")
st.title("User Profiling and Segmentation")
st.write("Kullanici davranis bilgilerine gore profili benzer kullanici grubuna ata.")
with st.form("profile"):
    row = {}
    cols = st.columns(2)
    cats = {"Gender": sorted(DATA["Gender"].dropna().unique()), "Income Level": sorted(DATA["Income Level"].dropna().unique())}
    for i, name in enumerate(features):
        with cols[i % 2]:
            if name in cats:
                row[name] = st.selectbox(name, cats[name])
            else:
                row[name] = st.number_input(name, value=float(DATA[name].median()))
    submit = st.form_submit_button("Profili sinifla", type="primary")
if submit:
    cluster = int(model.predict(pd.DataFrame([row], columns=features))[0])
    st.success(f"Kullanici segmenti: Kume {cluster}")
    DATA["Cluster"] = model.predict(DATA[features])
    st.dataframe(DATA.loc[DATA.Cluster == cluster].head(8), use_container_width=True)

