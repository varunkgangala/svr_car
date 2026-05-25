import pickle
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from src.preprocessing import preprocess_data
from src.preprocessing import scale_features

def train_models(df):
    df=preprocess_data(df)
    X=df.drop("selling_price",axis=1)
    y=df["selling_price"]
    with open("models/feature_columns.pkl","wb") as f:
        pickle.dump(list(X.columns),f)
    X=scale_features(X)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    param_grid={
        "kernel":["rbf"],
        "C":[1,10,100],
        "gamma":["scale","auto"],
        "epsilon":[0.1,0.2,0.5]}
    grid=GridSearchCV(
        SVR(),
        param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1)
    grid.fit(X_train,y_train)
    best_model=grid.best_estimator_
    with open("models/svr_model.pkl","wb") as f:
        pickle.dump(best_model,f)
    return best_model,X_test,y_test