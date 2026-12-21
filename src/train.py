import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

with open("params.yaml") as f:
    p = yaml.safe_load(f)["train"]

df = pd.read_csv("data/raw/iris.csv")
df = df.drop(columns=["Id"])
X, y = df.drop(columns=["Species"]), df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=p["test_size"], random_state=p["random_state"])

model = RandomForestClassifier(
    n_estimators=p["n_estimators"],
    max_depth=p["max_depth"],
    random_state=p["random_state"])
model.fit(X_train, y_train)
print("Accuracy:", model.score(X_test, y_test))
joblib.dump(model, "models/model.pkl")