from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split    
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
import pickle
import numpy as np
import pandas as pd
# Load the iris dataset
iris = load_iris()
x = iris.data
y = iris.target
# Split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Train a Random Forest Classifier  
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)
# Make predictions on the test set
y_pred = model.predict(x_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print("Confusion Matrix:")
print(conf_matrix)
print("score", model.score(x_test, y_test))

with open('iris_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open("iris_model.pkl", "rb") as f:
    model = pickle.load(f)