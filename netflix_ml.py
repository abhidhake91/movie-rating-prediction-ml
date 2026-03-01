import pandas as pd

# Load datasets
movies = pd.read_csv("Netflix_Dataset_Movie.csv")
ratings = pd.read_csv("Netflix_Dataset_Rating.csv")

print("Movies shape:", movies.shape)
print("Ratings shape:", ratings.shape)

# -----------------------------
# LIMIT DATA FOR ASSIGNMENT
# -----------------------------
ratings = ratings.sample(n=1000000, random_state=42)

print("\nUsing limited ratings shape:", ratings.shape)

# Convert rating to numeric
ratings["Rating"] = pd.to_numeric(ratings["Rating"])

# Aggregate ratings
movie_ratings = ratings.groupby("Movie_ID").agg(
    Avg_Rating=("Rating", "mean"),
    Rating_Count=("Rating", "count")
).reset_index()

print("Aggregated shape:", movie_ratings.shape)

# Merge with movie dataset
data = pd.merge(movies, movie_ratings, on="Movie_ID")

print("Final merged dataset shape:", data.shape)
print(data.head())

# -----------------------------
# MACHINE LEARNING MODEL
# -----------------------------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Define Features and Target
X = data[["Year", "Rating_Count"]]
y = data["Avg_Rating"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)