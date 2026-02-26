import streamlit as st
import pandas as pd
import pickle
import os

# Set judul halaman
st.set_page_config(page_title="Iris Predictor", page_icon="🌸")

# Load model
model_path = 'model_iris.pkl'
if os.path.exists(model_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
else:
    st.error("File model tidak ditemukan! Pastikan model_iris.pkl ada di repo.")

st.title("🌸 Klasifikasi Spesies Bunga Iris")
st.markdown("Aplikasi ini memprediksi jenis bunga Iris berdasarkan ukuran kelopak dan mahkotanya.")

# Sidebar untuk input user
st.sidebar.header("Input Ukuran Bunga")

def user_input_features():
    sepal_length = st.sidebar.slider('Panjang Sepal (cm)', 4.3, 7.9, 5.8)
    sepal_width = st.sidebar.slider('Lebar Sepal (cm)', 2.0, 4.4, 3.0)
    petal_length = st.sidebar.slider('Panjang Petal (cm)', 1.0, 6.9, 4.3)
    petal_width = st.sidebar.slider('Lebar Petal (cm)', 0.1, 2.5, 1.3)
    
    data = {
        'sepal_length': sepal_length,
        'sepal_width': sepal_width,
        'petal_length': petal_length,
        'petal_width': petal_width
    }
    return pd.DataFrame(data, index=[0])

df_user = user_input_features()

# Tampilan Utama
st.subheader('Parameter Input Anda:')
st.write(df_user)

# Prediksi
if st.button('Prediksi Sekarang'):
    prediction = model.predict(df_user)
    prediction_proba = model.predict_proba(df_user)
    
    st.subheader('Hasil Prediksi:')
    st.success(f"Spesies: **{prediction[0].upper()}**")
    
    st.subheader('Probabilitas:')
    prob_df = pd.DataFrame(prediction_proba, columns=model.classes_)
    st.bar_chart(prob_df.T)
