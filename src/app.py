import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

st.set_page_config(page_title="Movie Box Office Analytics", layout="wide")
st.title("🎬 Movie Box Office Analysis & Revenue Prediction")

@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_movies.csv")

df = load_data()

tab1, tab2, tab3 = st.tabs(["📊 EDA Dashboard", "🤖 ML Revenue Predictor", "📁 Clean Dataset"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Movies", f"{len(df):,}")
    c2.metric("Avg Budget", f"${df['budget'].mean()/1e6:.1f}M")
    c3.metric("Avg Revenue", f"${df['revenue'].mean()/1e6:.1f}M")
    c4.metric("Avg Profit", f"${df['profit'].mean()/1e6:.1f}M")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.scatter(df, x="budget", y="revenue", color="vote_average", hover_data=["title"], title="Budget vs Revenue"), use_container_width=True)
    with col2:
        yearly = df.groupby("release_year")[["budget", "revenue"]].mean().reset_index()
        st.plotly_chart(px.line(yearly, x="release_year", y=["budget", "revenue"], title="Yearly Budget & Revenue Trend"), use_container_width=True)

with tab2:
    features = ["budget", "popularity", "runtime", "vote_average", "vote_count"]
    X_train, X_test, y_train, y_test = train_test_split(df[features], df["revenue"], test_size=0.2, random_state=42)
    lr = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

    m1, m2 = st.columns(2)
    m1.metric("Linear Regression R²", f"{r2_score(y_test, lr.predict(X_test)):.3f}")
    m2.metric("Random Forest R² (Best)", f"{r2_score(y_test, rf.predict(X_test)):.3f}")

    st.subheader("🎯 Predict New Movie Revenue")
    p1, p2, p3 = st.columns(3)
    b = p1.number_input("Budget ($)", 100000, 400000000, 50000000, 1000000)
    pop = p2.slider("Popularity", 1.0, 200.0, 45.0)
    run = p3.slider("Runtime (mins)", 60, 240, 120)
    vote = p1.slider("IMDb Rating", 1.0, 10.0, 7.2)
    cnt = p2.number_input("Vote Count", 10, 15000, 1500)

    if st.button("Predict Revenue"):
        pred = float(rf.predict([[b,pop,run,vote,cnt]])[0])
        st.success(f"💰 Predicted Box Office Revenue: **${pred:,.2f}**")

with tab3:
    st.dataframe(df[["title", "release_year", "budget", "revenue", "profit", "vote_average"]].head(100))