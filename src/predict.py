import pickle
import pandas as pd
from src.preprocessing import scale_features

def predict_price(data):
    with open("models/svr_model.pkl","rb") as f:
        model=pickle.load(f)
    with open("models/feature_columns.pkl","rb") as f:
        columns=pickle.load(f)
    df=pd.DataFrame([data])
    df=df[columns]
    X=scale_features(df,training=False)
    prediction=model.predict(X)
    return prediction[0]