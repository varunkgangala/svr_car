import matplotlib.pyplot as plt
import seaborn as sns

def target_distribution(df):
    fig,ax=plt.subplots()
    sns.histplot(
        df["selling_price"],
        kde=True,
        ax=ax)
    return fig

def fuel_price_plot(df):
    fig,ax=plt.subplots()
    sns.boxplot(
        x="fuel",
        y="selling_price",
        data=df,
        ax=ax
    )
    return fig

def transmission_plot(df):
    fig,ax=plt.subplots()
    sns.boxplot(
        x="transmission",
        y="selling_price",
        data=df,
        ax=ax)
    return fig
def owner_plot(df):
    fig,ax=plt.subplots()
    sns.boxplot(
        x="owner",
        y="selling_price",
        data=df,
        ax=ax)
    return fig

def seller_plot(df):
    fig,ax=plt.subplots()
    sns.boxplot(
        x="seller_type",
        y="selling_price",
        data=df,
        ax=ax)
    return fig

def age_price_plot(df):
    fig,ax=plt.subplots()
    sns.scatterplot(
        x="car_age",
        y="selling_price",
        data=df,
        ax=ax)
    return fig

def km_price_plot(df):
    fig,ax=plt.subplots()
    sns.scatterplot(
        x="km_driven",
        y="selling_price",
        data=df,
        ax=ax)
    return fig

def actual_vs_predicted(y_test,y_pred):
    fig,ax=plt.subplots()
    ax.scatter(y_test,y_pred)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    return fig

def residual_plot(y_test,y_pred):
    fig,ax=plt.subplots()
    residuals=y_test-y_pred
    sns.histplot(
        residuals,
        kde=True,
        ax=ax)
    return fig