import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load Dataset (Make sure you download 'Crop_recommendation.csv' from Kaggle)
# Dataset columns expected: N, P, K, temperature, humidity, ph, rainfall, label
df = pd.read_csv('../dataset/crop_recommendation.csv')

# 2. Prepare Data
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 5. Save Model
joblib.dump(model, 'agri_model.pkl')
print(f"Model trained! Accuracy: {model.score(X_test, y_test)*100:.2f}%")