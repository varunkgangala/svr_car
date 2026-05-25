import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
def preprocess_data(df,training=True):
    df=df.copy()
    df.drop_duplicates(inplace=True)
    current_year=2025
    df["car_age"]=current_year-df["year"]
    df["brand"]=df["name"].apply(lambda x:x.split()[0])
    df.drop(["name","year"],axis=1,inplace=True)
    categorical_cols=[
        "fuel",
        "seller_type",
        "transmission",
        "owner",
        "brand"]
    encoders={}
    if training:
        for col in categorical_cols:
            le=LabelEncoder()
            df[col]=le.fit_transform(df[col])
            encoders[col]=le
        with open("models/label_encoders.pkl","wb") as f:
            pickle.dump(encoders,f)

    else:
        with open("models/label_encoders.pkl","rb") as f:
            encoders=pickle.load(f)
        for col in categorical_cols:
            df[col]=encoders[col].transform(df[col])
    return df

def scale_features(X,training=True):
    if training:
        scaler=StandardScaler()
        X_scaled=scaler.fit_transform(X)
        with open("models/scaler.pkl","wb") as f:
            pickle.dump(scaler,f)
        return X_scaled
    with open("models/scaler.pkl","rb") as f:
        scaler=pickle.load(f)
    return scaler.transform(X)