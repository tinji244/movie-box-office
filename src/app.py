import ast
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import f_oneway
from sklearn.ensemble import RandomForestRegressor

st.title("Movie Box Office Analysis & Prediction")
df = pd.read_csv("data/cleaned_movies.csv")
st.subheader("1. Data Cleaning")

raw_movies = pd.read_csv("data/tmdb_5000_movies.csv")
raw_credits = pd.read_csv("data/tmdb_5000_credits.csv").rename(columns={"movie_id": "id"})

df = pd.merge(raw_movies, raw_credits[["id", "cast", "crew"]], on="id")
df["runtime"] = df["runtime"].fillna(df["runtime"].median())
df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()
df["profit"] = df["revenue"] - df["budget"]

st.write(f"**Raw Movies:** {len(raw_movies)} | **Cleaned Movies (Valid Budget & Revenue):** {len(df)}")

fig_clean, ax_clean = plt.subplots(figsize=(6, 3))
ax_clean.bar(["Raw Dataset", "Cleaned Dataset"], [len(raw_movies), len(df)], color=["gray", "green"])
ax_clean.set_ylabel("Number of Movies")
ax_clean.set_title("Data Cleaning: Raw vs Cleaned Movies Count")
st.pyplot(fig_clean)
st.subheader("2. Exploratory Data Analysis (Budget vs Revenue)")
fig1, ax1 = plt.subplots(figsize=(7, 3.5))
ax1.scatter(df["budget"], df["revenue"], alpha=0.5, color="royalblue")
ax1.set_xlabel("Budget ($)")
ax1.set_ylabel("Revenue ($)")
ax1.set_title("Budget vs Box Office Revenue")
st.pyplot(fig1)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def extract_genre(val):
    if pd.isna(val):
        return "Unknown"
    try:
        data = ast.literal_eval(str(val))
        if isinstance(data, list) and len(data) > 0:
            first = data[0]
            return first["name"] if isinstance(first, dict) else str(first)
    except Exception:
        pass
    return str(val).split(",")[0].strip()

df["main_genre"] = df["genres"].apply(extract_genre)
df_valid = df[df["main_genre"] != "Unknown"]
top_genres = df_valid["main_genre"].value_counts().head(5).index

st.subheader("3. One-Way ANOVA Test & Top Genres Revenue")
groups = [df_valid[df_valid["main_genre"] == g]["revenue"].dropna() for g in top_genres]
f_stat, p_value = f_oneway(*groups)

st.write(f"**ANOVA F-Statistic:** {f_stat:.4f} | **ANOVA P-Value:** {p_value:.4e}")
if p_value < 0.05:
    st.success("Significant difference exists in box office revenue across top genres.")

fig2, ax2 = plt.subplots(figsize=(7, 3.5))
avg_rev = df_valid[df_valid["main_genre"].isin(top_genres)].groupby("main_genre")["revenue"].mean()
avg_rev.plot(kind="bar", ax=ax2, color="teal")
ax2.set_ylabel("Average Revenue ($)")
ax2.set_title("Average Box Office Revenue by Top 5 Genres")
plt.xticks(rotation=0)
st.pyplot(fig2)

st.subheader("4. ML Models Comparison & Revenue Prediction")
X = df[["budget", "popularity", "runtime", "vote_average"]]
y = df["revenue"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

st.write(f"**Linear Regression R2:** {r2_score(y_test, lr.predict(X_test)):.4f} | **Random Forest R2:** {r2_score(y_test, rf.predict(X_test)):.4f}")

fig3, ax3 = plt.subplots(figsize=(7, 3.5))
ax3.scatter(y_test, rf.predict(X_test), alpha=0.5, color="darkorange")
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
ax3.set_xlabel("Actual Revenue ($)")
ax3.set_ylabel("Predicted Revenue ($)")
ax3.set_title("Random Forest: Actual vs Predicted Revenue")
st.pyplot(fig3)

budget = st.number_input("Budget ($)", min_value=1000, value=50000000)
popularity = st.number_input("Popularity", min_value=0.0, value=25.0)
runtime = st.number_input("Runtime (mins)", min_value=30, value=120)
vote = st.slider("Vote Average", 1.0, 10.0, 6.5)

if st.button("Predict Revenue"):
    lr_val = lr.predict([[budget, popularity, runtime, vote]])[0]
    rf_val = rf.predict([[budget, popularity, runtime, vote]])[0]
    st.info(f"Linear Regression Prediction: ${lr_val:,.2f}")
    st.success(f"Random Forest Prediction (Best Model): ${rf_val:,.2f}")