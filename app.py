import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.title("📱 Google Play Store Data Analysis Dashboard")

# Load datasets
apps = pd.read_csv("apps.csv")
reviews = pd.read_csv("user_reviews.csv")

# -------------------------------
# DATA CLEANING
# -------------------------------

apps.drop_duplicates(subset="App", inplace=True)
apps.drop("Unnamed: 0", axis=1, inplace=True)

apps["Reviews"] = pd.to_numeric(apps["Reviews"], errors="coerce")

apps["Installs"] = apps["Installs"].astype(str)
apps["Installs"] = apps["Installs"].str.replace(",", "")
apps["Installs"] = apps["Installs"].str.replace("+", "")
apps["Installs"] = pd.to_numeric(apps["Installs"], errors="coerce")

apps["Price"] = apps["Price"].astype(str).str.replace("$", "")
apps["Price"] = pd.to_numeric(apps["Price"], errors="coerce")

apps["Size"] = apps["Size"].astype(str)
apps["Size"] = apps["Size"].str.replace("M", "000")
apps["Size"] = apps["Size"].str.replace("k", "")
apps["Size"] = apps["Size"].replace("Varies with device", np.nan)
apps["Size"] = pd.to_numeric(apps["Size"], errors="coerce")

apps.dropna(subset=["Rating"], inplace=True)

# -------------------------------
# SIDEBAR FILTER
# -------------------------------

st.sidebar.header("Filters")

category = st.sidebar.selectbox(
    "Select Category",
    ["All"] + list(apps["Category"].unique())
)

if category != "All":
    apps = apps[apps["Category"] == category]

# -------------------------------
# DATA OVERVIEW
# -------------------------------

st.subheader("Dataset Overview")

st.write("Apps Dataset Shape:", apps.shape)
st.write(apps.head())

# -------------------------------
# CATEGORY DISTRIBUTION
# -------------------------------

st.subheader("Top App Categories")

fig1, ax1 = plt.subplots()

apps["Category"].value_counts().head(10).plot(
    kind="bar",
    ax=ax1
)

ax1.set_title("Top 10 Categories")

st.pyplot(fig1)

# -------------------------------
# RATING DISTRIBUTION
# -------------------------------

st.subheader("Rating Distribution")

fig2, ax2 = plt.subplots()

sns.histplot(apps["Rating"], bins=20, ax=ax2)

ax2.set_title("App Rating Distribution")

st.pyplot(fig2)

# -------------------------------
# REVIEWS VS RATING
# -------------------------------

st.subheader("Reviews vs Rating")

fig3, ax3 = plt.subplots()

sns.scatterplot(
    x="Reviews",
    y="Rating",
    data=apps,
    ax=ax3
)

ax3.set_title("Reviews vs Rating")

st.pyplot(fig3)

# -------------------------------
# FREE VS PAID APPS
# -------------------------------

st.subheader("Free vs Paid Apps")

fig4, ax4 = plt.subplots()

apps["Type"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    ax=ax4
)

st.pyplot(fig4)

# -------------------------------
# SENTIMENT ANALYSIS
# -------------------------------

st.subheader("User Sentiment Analysis")

merged = pd.merge(apps, reviews, on="App", how="inner")

fig5, ax5 = plt.subplots()

merged["Sentiment"].value_counts().plot(
    kind="bar",
    ax=ax5
)

ax5.set_title("User Sentiment Distribution")

st.pyplot(fig5)

# -------------------------------
# CORRELATION HEATMAP
# -------------------------------

st.subheader("Correlation Heatmap")

fig6, ax6 = plt.subplots()

corr = apps[["Rating","Reviews","Installs","Price"]].corr()

sns.heatmap(corr, annot=True, ax=ax6)

st.pyplot(fig6)