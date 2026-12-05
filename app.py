import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Titanic Survival Analysis", page_icon="🚢")


@st.cache_data
def load_data():
    df = sns.load_dataset("titanic")
    df = df[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare"]].copy()
    df["age"] = df["age"].fillna(df["age"].median())
    return df


def features(df):
    x = df.drop(columns="survived", errors="ignore").copy()
    x["sex"] = (x["sex"] == "female").astype(int)
    return x


@st.cache_resource
def train_model(df):
    x_train, x_test, y_train, y_test = train_test_split(
        features(df), df["survived"], test_size=0.2, random_state=42, stratify=df["survived"]
    )
    model = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    return model, model.score(x_test, y_test)


df = load_data()
model, accuracy = train_model(df)

st.title("🚢 Titanic Survival Analysis")

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['survived'].mean():.1%}")
col3.metric("Model test accuracy", f"{accuracy:.1%}")

st.subheader("Survival rate by group")
labels = {"Gender": "sex", "Passenger class": "pclass"}
choice = st.selectbox("Group by", list(labels))
st.bar_chart(df.groupby(labels[choice])["survived"].mean())

st.subheader("Would this passenger survive?")
pclass = st.selectbox("Class", [1, 2, 3])
sex = st.radio("Gender", ["male", "female"], horizontal=True)
age = st.slider("Age", 1, 80, 22)
sibsp = st.number_input("Siblings / spouses aboard", 0, 8, 0)
parch = st.number_input("Parents / children aboard", 0, 6, 0)
fare = st.slider("Fare", 0, 512, 32)

passenger = pd.DataFrame(
    [{"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp, "parch": parch, "fare": fare}]
)
probability = model.predict_proba(features(passenger))[0, 1]
st.metric("Survival probability", f"{probability:.1%}")
