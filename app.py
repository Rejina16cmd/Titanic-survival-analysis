import matplotlib.pyplot as plt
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
    df["age_known"] = df["age"]
    df["age"] = df["age"].fillna(df["age"].median())
    return df


def features(df):
    x = df[["pclass", "sex", "age", "sibsp", "parch", "fare"]].copy()
    x["sex"] = (x["sex"] == "female").astype(int)
    return x


@st.cache_resource
def train_model(df):
    x_train, x_test, y_train, y_test = train_test_split(
        features(df), df["survived"], test_size=0.2, random_state=42, stratify=df["survived"]
    )
    model = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    return model, model.score(x_test, y_test)


def survival_chart(groups, title):
    rates = groups.mean() * 100
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(rates.index.astype(str), rates.values, color="#2a78d6", width=0.6)
    ax.bar_label(bars, fmt="%.0f%%", padding=3)
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


df = load_data()
model, accuracy = train_model(df)

st.title("🚢 Titanic Survival Analysis")

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survived", f"{df['survived'].mean():.1%}")
col3.metric("Model accuracy", f"{accuracy:.1%}")

charts, predict = st.tabs(["📊 Analysis", "🔮 Prediction"])

with charts:
    survival_chart(df.groupby("sex")["survived"], "Survival rate by gender")
    survival_chart(df.groupby("pclass")["survived"], "Survival rate by passenger class")
    age_group = pd.cut(
        df["age_known"], [0, 12, 18, 40, 60, 100],
        labels=["0-12", "13-18", "19-40", "41-60", "60+"],
    )
    survival_chart(df.groupby(age_group, observed=False)["survived"], "Survival rate by age")
    st.caption("Age chart includes only passengers whose age is recorded.")

with predict:
    left, right = st.columns(2)
    pclass = left.selectbox("Class", [1, 2, 3])
    sex = right.radio("Gender", ["male", "female"], horizontal=True)
    age = st.slider("Age", 1, 80, 22)
    sibsp = left.number_input("Siblings / spouses", 0, 8, 0)
    parch = right.number_input("Parents / children", 0, 6, 0)
    fare = st.slider("Fare", 0, 512, 32)

    passenger = pd.DataFrame(
        [{"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp, "parch": parch, "fare": fare}]
    )
    probability = model.predict_proba(features(passenger))[0, 1]
    st.metric("Survival probability", f"{probability:.1%}")
    st.progress(float(probability))
