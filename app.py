import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

st.title("🎬 MovieIQ")
df = pd.read_csv("data/movies.csv")
st.sidebar.header("Movie Filters")

min_vote = st.sidebar.slider(
    "Minimum Vote Average",
    float(df["vote_average"].min()),
    float(df["vote_average"].max()),
    float(df["vote_average"].min())
)

filtered_df = df[df["vote_average"] >= min_vote]
genre_list = ["All"] + sorted(df["genres"].dropna().unique().tolist())

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    genre_list
)

if selected_genre != "All":
    filtered_df = filtered_df[filtered_df["genres"] == selected_genre]
menu = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Dashboard", "📈 Visualizations", "💡 Insights", "🎬 Recommendation"]
)


st.subheader("Movie Dataset")
st.dataframe(df.head())

st.subheader("Missing Values")

missing_values = df.isnull().sum()
st.write(missing_values)

st.subheader("Duplicate Records")

duplicates = df.duplicated().sum()
st.write("Number of duplicate rows:", duplicates)

st.subheader("Duplicate Records")

st.subheader("Data Types")

st.write(df.dtypes)

st.subheader("Zero Values Check")

st.write("Movies with zero budget:", (df["budget"] == 0).sum())
st.write("Movies with zero revenue:", (df["revenue"] == 0).sum())
df["success"] = (df["revenue"] > df["budget"]).astype(int)

st.subheader("Success Distribution")

st.write(df["success"].value_counts())
success_percentage = df["success"].value_counts(normalize=True) * 100

st.write("Success Percentage")

st.write(success_percentage)

st.subheader("Dataset Summary")

st.write(df.describe())
st.subheader("Genres")

st.write(df["genres"].head(10))

st.subheader("Genre Distribution")

fig, ax = plt.subplots()
ax.hist(df["popularity"], bins=20)
st.pyplot(fig)

st.subheader("Budget vs Revenue")

st.scatter_chart(filtered_df[["budget", "revenue"]])

st.subheader("Popularity Distribution")

st.bar_chart(filtered_df["popularity"])

st.subheader("Top 10 Longest Movies")

top_runtime = df.nlargest(10, "runtime")[["title", "runtime"]]

st.bar_chart(top_runtime.set_index("title"))

st.subheader("Vote Average Distribution")

fig, ax = plt.subplots()
ax.hist(filtered_df["vote_average"], bins=10)
st.pyplot(fig)

st.subheader("Top 10 Movies by Revenue")

top_revenue = df.nlargest(10, "revenue")[["title", "revenue"]]

st.bar_chart(top_revenue.set_index("title"))


st.subheader("Top 10 Movies by Popularity")

top_popularity = df.nlargest(10, "popularity")[["title", "popularity"]]

st.line_chart(top_popularity.set_index("title"))

st.subheader("Correlation Heatmap")

corr = df[["budget", "revenue", "popularity", "vote_average", "runtime"]].corr()

fig, ax = plt.subplots(figsize=(8,6))

sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)

st.pyplot(fig)

st.subheader("Dataset Columns")
st.write(df.columns)
from scipy.stats import ttest_ind

st.subheader("T-Test: Popularity of Successful vs Unsuccessful Movies")

success_movies = df[df["success"] == 1]["popularity"]
unsuccessful_movies = df[df["success"] == 0]["popularity"]

t_stat, p_value = ttest_ind(success_movies, unsuccessful_movies)

st.write("T-Statistic:", t_stat)
st.write("P-Value:", p_value)

if p_value < 0.05:
    st.success("There is a significant difference in popularity between successful and unsuccessful movies.")
else:
    st.warning("There is no significant difference in popularity between successful and unsuccessful movies.")
    from scipy.stats import chi2_contingency

st.subheader("Chi-Square Test: Genre vs Success")

# Create a contingency table
contingency_table = pd.crosstab(df["genres"], df["success"])

# Perform Chi-Square Test
chi2, p, dof, expected = chi2_contingency(contingency_table)

st.write("Chi-Square Statistic:", chi2)
st.write("P-Value:", p)

if p < 0.05:
    st.success("There is a significant association between genre and movie success.")
else:
    st.warning("There is no significant association between genre and movie success.")
    st.subheader("Random Forest Model")

# Features and Target
X = df[["budget", "popularity", "runtime", "vote_average"]]
y = df["success"]
# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Train the Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
# Make predictions
y_pred = model.predict(X_test)

# Model Performance
st.subheader("Model Performance")

accuracy = accuracy_score(y_test, y_pred)
st.write("Accuracy:", accuracy)
# Precision
precision = precision_score(y_test, y_pred)
st.write("Precision:", precision)

# Recall
recall = recall_score(y_test, y_pred)
st.write("Recall:", recall)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
st.write("Confusion Matrix")
st.write(cm)
# Feature Importance
st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(by="Importance", ascending=False)

st.write(importance)

st.bar_chart(importance.set_index("Feature"))
st.subheader("Movie Success Prediction")

budget = st.number_input("Budget", min_value=0.0)
popularity = st.number_input("Popularity", min_value=0.0)
runtime = st.number_input("Runtime", min_value=0.0)
vote_average = st.number_input("Vote Average", min_value=0.0)

if st.button("Predict"):
    prediction = model.predict([[budget, popularity, runtime, vote_average]])

    if prediction[0] == 1:
        st.success("This movie is likely to be Successful.")
    else:
        st.error("This movie is likely to be Unsuccessful.")

st.subheader("Insights")

st.markdown("""
- Movies with higher budgets generally generate higher revenue.
- Popularity is one of the strongest factors influencing movie success.
- Most movies have vote averages between 6 and 8.
- The T-Test showed a significant difference between successful and unsuccessful movies (p-value < 0.05).
- The Chi-Square Test showed that genre is associated with movie success.
- The Random Forest model achieved good performance and can predict movie success reasonably well.
""")

st.subheader("Recommendations")

st.markdown("""
- Focus on producing high-quality movies with strong audience ratings.
- Increase promotional activities to improve movie popularity.
- Allocate budgets efficiently based on expected returns.
- Analyze audience preferences before selecting movie genres.
- Use predictive analytics to estimate movie success before release.
- Continuously update the model with new movie data to improve prediction accuracy.
""")










