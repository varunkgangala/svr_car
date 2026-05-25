import streamlit as st
import pandas as pd
from src.data_loader import load_data
from src.train_model import train_models
from src.evaluation import evaluate_model
from src.visualization import *

st.set_page_config(page_title="SVR Car Price Prediction",layout="wide")
st.title("Used Car Price Prediction Using SVR")
df=load_data("data/CAR_DETAILS_FROM_CAR_DEKHO.csv")
page=st.sidebar.radio(
    "Navigation",[
        "Home",
        "Dataset",
        "EDA",
        "Train Model"])
if page=="Home":
    st.subheader("Business Problem")
    st.write("Predict used car selling price using Support Vector Regression.")
if page=="Dataset":
    st.dataframe(df.head())
    st.write(df.shape)
    st.write(df.describe())
if page=="EDA":
    current_year=2025
    eda_df=df.copy()
    eda_df["car_age"]=current_year-eda_df["year"]
    st.pyplot(target_distribution(eda_df))
    st.pyplot(fuel_price_plot(eda_df))
    st.pyplot(transmission_plot(eda_df))
    st.pyplot(owner_plot(eda_df))
    st.pyplot(seller_plot(eda_df))
    st.pyplot(age_price_plot(eda_df))
    st.pyplot(km_price_plot(eda_df))
if page=="Train Model":
    with st.spinner("Training SVR..."):
        model,X_test,y_test=train_models(df)
        results=evaluate_model(model,X_test,y_test)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("MAE",round(results["MAE"],2))
    c2.metric("MSE",round(results["MSE"],2))
    c3.metric("RMSE",round(results["RMSE"],2))
    c4.metric("R²",round(results["R2"],4))
    st.pyplot(actual_vs_predicted(
            y_test,
            results["y_pred"]))
    st.pyplot(residual_plot(
            y_test,
            results["y_pred"]))