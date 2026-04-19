import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

import abclinear
import abclogaritma
import polyy

st.set_page_config(layout="wide")


# Input Dataset

df = pd.read_excel("dataset harga emas2.xlsx")

Volume = df["volume"].astype(float).values
Usd    = df["Nilai Tukar USD"].astype(float).values
Harga = df["Harga"].astype(float).values

bias_koreksi = 900000


# SIDEBAR INPUT

st.sidebar.header("Input Prediksi")

volume_input = st.sidebar.number_input(
    "Volume",
    value=float(np.mean(Volume)),
    step=0.01
)

Usd_input = st.sidebar.number_input(
    "Usd",
    value=float(np.mean(Usd)),
    step=0.01
)

model_choice = st.sidebar.selectbox(
    "Pilih Model",
    ["Linear + ABC", "Log-Linear + ABC", "Polynomial + ABC"]
)

run_btn = st.sidebar.button("Hitung Prediksi")


# Judul 

st.title("Prediksi Harga Emas Menggunakan Algoritma ABC")
st.markdown("Menggunakan tiga model: **Linear**, **Log-Linear**, dan **Polynomial Degree-2**.")


# RUN MODEL

if run_btn:

    if model_choice == "Linear + ABC":

        y_pred, rmse_hist, R2, RMSE, MAE, MAPE = abclinear.get_linear_results()

        bias, w = abclinear.params_to_real(abclinear.best_f)

        y_pred = y_pred + bias_koreksi

        harga_prediksi = bias + w[0]*volume_input + w[1]*Usd_input + bias_koreksi


    elif model_choice == "Log-Linear + ABC":

        y_pred, rmse_hist, R2, RMSE, MAE, MAPE, best_f = abclogaritma.get_log_results()

        bias, w = abclogaritma.params_to_real(best_f)

        y_pred = y_pred + bias_koreksi

        harga_prediksi = bias + w[0]*np.log(volume_input) + w[1]*np.log(Usd_input) + bias_koreksi


    else:

        y_pred, rmse_hist, R2, RMSE, MAE, MAPE, w, bias = polyy.get_poly_results()

        y_pred = y_pred + bias_koreksi

        # standardisasi input
        V_mean = Volume.mean()
        V_std = Volume.std()

        I_mean = Usd.mean()
        I_std = Usd.std()

        Vn = (volume_input - V_mean) / V_std
        In = (Usd_input - I_mean) / I_std

        x_poly = np.array([
            Vn,
            In,
            Vn * In,
            Vn**2,
            In**2
        ])

        harga_prediksi = bias + x_poly @ w + bias_koreksi            
    
    # HASIL METRIC
    
    st.header("Hasil Prediksi")

    col1, col2, col3 = st.columns(3)

    col1.metric("Prediksi Harga Emas", f"Rp {harga_prediksi:,.2f}")
    col2.metric("R² Model", f"{R2:.6f}")
    col3.metric("RMSE (Rp)", f"{RMSE:,.2f}")

    st.markdown("---")

    
    # TABS
    
    tab1, tab2 = st.tabs(["Kurva Konvergensi ABC", " Scatter Plot Aktual vs Prediksi"])

    # KONVERGENSI 
    with tab1:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            y=rmse_hist,
            mode='lines',
            name="RMSE"
        ))
        fig2.update_layout(
            title="Kurva Konvergensi RMSE",
            xaxis_title="Iterasi",
            yaxis_title="RMSE"
        )
        st.plotly_chart(fig2, use_container_width=True)

    # SCATTER 
    with tab2:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=Harga,
            y=y_pred,
            mode='markers',
            name="Data"
        ))

        fig.add_trace(go.Scatter(
            x=[Harga.min(), Harga.max()],
            y=[Harga.min(), Harga.max()],
            mode='lines',
            line=dict(dash="dash"),
            name="Ideal"
        ))

        fig.update_layout(
            title="Scatter Harga Aktual vs Prediksi",
            xaxis_title="Harga Aktual",
            yaxis_title="Harga Prediksi"
        )

        st.plotly_chart(fig, use_container_width=True)