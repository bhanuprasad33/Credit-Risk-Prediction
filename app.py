import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from src.train import FEATURES
st.title("Credit Risk Prediction")
st.warning("Synthetic-data demonstration. Not for real lending decisions.")
path=Path(__file__).parent/"models/model.joblib"
if not path.exists():
    st.info("Run python src/train.py first.")
    st.stop()
model=joblib.load(path)
values=[st.number_input("Annual income",min_value=0.,value=50000.),st.slider("Debt ratio",0.,1.,.3),st.slider("Credit history (years)",0.,30.,5.),st.number_input("Late payments",min_value=0,value=1)]
if st.button("Estimate risk"):
    p=model.predict_proba(pd.DataFrame([values],columns=FEATURES))[0,1]
    st.metric("Estimated default probability",f"{p:.1%}")
