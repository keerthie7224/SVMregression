import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score

df = pd.read_csv("student_por_cleaned.csv")

for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

X = df.drop("G3", axis=1)
y = df["G3"]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

model = SVR(kernel='rbf')

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, pred))

pickle.dump(model, open("svr_model.pkl", "wb"))
pickle.dump(scaler, open("svr_scaler.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("svr_features.pkl", "wb"))

print("SVR Model Saved")