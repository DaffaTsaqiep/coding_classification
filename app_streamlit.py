import streamlit as st
import pandas as pd
import joblib

model = joblib.load("Model Coding.joblib")

st.title("Klasifikasi Level Coding")
st.markdown("model ini mengklasifikasi level coding anda berdasarkan Jam Koding anda, Bahasa dan Typing Speed anda!")


hours_coding_daily = st.slider("Hours Coding Daily", 5.5, 1.0, 3.0)
preferred_language = st.pills("Prefered Language",["Python", "C++", "Java"],default = "Python")
typing_speed = st.slider("Typing Speed",65.0, 20.0, 40.0)
import_usage = st.pills("Import Usage",["Yes","No"],default = "Yes")
oop_usage = st.pills("OOP usage",["Yes","No"],default = "No")

if st.button("Prediksi", type="primary"):
	data = pd.DataFrame([[hours_coding_daily,preferred_language,typing_speed,import_usage,oop_usage]], columns=["hours_coding_daily","preferred_language","typing_speed", "import_usage","oop_usage"])
	prediksi = model.predict(data)[0]
	presentase = max(model.predict_proba(data)[0])
	st.success(f"Prediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()
	


