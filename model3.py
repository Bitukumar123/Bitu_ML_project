import pandas as pd
df = pd.read_csv("dataset.csv")

print(df)
print(df.columns.tolist())
from sklearn.preprocessing import LabelEncoder

le_furnishing = LabelEncoder()
le_facing = LabelEncoder()

df["furnishing"] = le_furnishing.fit_transform(df["furnishing"])
df["facing"] = le_facing.fit_transform(df["facing"])
print(df)
X = df.drop(columns=[
    "Unnamed: 0",
    "Not Found",
    "Not Found.1",
    "Intercom.1",
    "+10",
    "+2",
    "+5",
    "price_numeric",
    "+7"
], errors="ignore")
y = df["price_numeric"]
print(X.columns)
print(X)
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size =0.2,random_state =42)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.4f}")
print(f"R^2 Score: {r2:.4f}")
import pickle
with open('house_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)


