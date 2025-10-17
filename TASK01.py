
#Step 1: Load the Dataset and Prepare Data

from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X = data.data
y = data.target

#Step 2: Split Data into Training and Testing Sets.

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Step 3: Train Classification Models

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Logistic Regression
lr_model = LogisticRegression(max_iter=10000)
lr_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# SVM
svm_model = SVC(random_state=42)
svm_model.fit(X_train, y_train)

#Step 4: Evaluate Model Performance

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return accuracy, precision, recall, f1

print("Logistic Regression Metrics:", evaluate_model(lr_model, X_test, y_test))
print("Random Forest Metrics:", evaluate_model(rf_model, X_test, y_test))
print("SVM Metrics:", evaluate_model(svm_model, X_test, y_test))

#Step 5: Explain Feature Importance (for Random Forest)

import pandas as pd
feature_importances = pd.Series(rf_model.feature_importances_, index=data.feature_names).sort_values(ascending=False)
print("Feature Importances (Random Forest):\n", feature_importances)

#save trained model

model_file = "random_forest_trained_model.pkl"
import pickle
with open(model_file,"wb") as file:
    pickle.dump(rf_model,file)
print("model was successiful saved")

#load the model and predict

breast_cancer_predector_model = pickle.load(open("random_forest_trained_model.pkl","rb"))
output_predicted = breast_cancer_predector_model.predict(X_test)
