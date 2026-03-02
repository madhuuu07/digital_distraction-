import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("data.csv")
print("Dataset Loaded Successfully!\n")

# -----------------------------
# 2. Separate Features & Target
# -----------------------------
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# -----------------------------
# 3. Feature Scaling
# -----------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 5. Model Training
# -----------------------------
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
print("\n--- Feature Importance (Logistic Regression Coefficients) ---")

feature_names = data.columns[:-1]

for feature, coef in zip(feature_names, model.coef_[0]):
    print(f"{feature}: {coef}")


# 6. Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 7. Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
from sklearn.neural_network import MLPClassifier

print("\n--- Deep Learning Model (Neural Network) ---")

nn_model = MLPClassifier(hidden_layer_sizes=(50, 30), max_iter=2000, random_state=42)
nn_model.fit(X_train, y_train)

nn_pred = nn_model.predict(X_test)

nn_accuracy = accuracy_score(y_test, nn_pred)
print("Neural Network Accuracy:", nn_accuracy)
print("\n--- Statistical Analysis ---")
print("Mean Screen Time:", data["ScreenTime"].mean())
print("Correlation between CGPA & ScreenTime:")
print(data["CGPA"].corr(data["ScreenTime"]))
print("\n--- Visualizing Screen Time vs Distraction Level ---")

data.boxplot(column="ScreenTime", by="DistractionLevel")
plt.title("Screen Time vs Distraction Level")
plt.suptitle("")
plt.show()
print("\n--- AI-Based Insight Generator ---")

def generate_insight(screen_time, social_hours, gaming_hours, prediction):
    if prediction == "High":
        return f"High distraction detected. Screen time ({screen_time} hrs) and social media usage ({social_hours} hrs) may be major factors."
    elif prediction == "Medium":
        return f"Moderate distraction observed. Gaming hours ({gaming_hours} hrs) could be contributing."
    else:
        return "Low distraction level. Student maintains balanced digital habits."

# Example: Take first test sample
sample_index = 0
sample_features = data.iloc[sample_index]

prediction = model.predict([X_test[0]])[0]

insight = generate_insight(
    sample_features["ScreenTime"],
    sample_features["SocialMediaHours"],
    sample_features["GamingHours"],
    prediction
)

print("Predicted Level:", prediction)
print("Generated Insight:", insight)
print("\n--- Unsupervised Learning: K-Means Clustering ---")

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

data["Cluster"] = clusters

print("Cluster counts:")
print(data["Cluster"].value_counts())
print("\n--- Dimensionality Reduction using PCA ---")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)