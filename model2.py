from sklearn.datasets import load_breast_cancer
import pandas as pd 
data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
print(df.head())
print(df.columns.tolist())
from sklearn.model_selection import train_test_split
X = df.drop("target",axis=1)
y = df["target"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size =0.2,random_state=42)
print(X_train.shape)
print(y_test.shape)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

models ={
 "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "GaussianNB": GaussianNB()
    
}
for name,model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    score = model.score(X_test, y_test)

    print(f"{name}: {score:.4f}")
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{name}: {accuracy:.4f}")
    
model2 = GaussianNB()
model2.fit(X_train,y_train)
Y_pred = model2.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

import pickle
with open('breast_cancer_model.pkl', 'wb') as f:
    pickle.dump(model2, f)
with open("breast_cancer_model.pkl", "rb") as f:
    model2 = pickle.load(f)