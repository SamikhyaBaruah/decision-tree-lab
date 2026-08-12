"""
decision_tree_model.py
-----------------------
Aim: Build and evaluate a Decision Tree classifier to predict a
football match outcome (Win / Loss) from in-match team statistics.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

df = pd.read_csv("football_matches.csv")
print("First 5 rows:\n", df.head())
print("\nDataset shape:", df.shape)
print("\nClass distribution:\n", df["Result"].value_counts())

X = df[["Possession_%", "ShotsOnTarget", "Corners", "Fouls", "HomeAdvantage"]]
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.2%}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
print("Confusion Matrix:\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("output_confusion_matrix.png", dpi=150)
plt.close()

plt.figure(figsize=(16, 8))
plot_tree(model, feature_names=X.columns, class_names=model.classes_,
          filled=True, rounded=True, fontsize=9)
plt.title("Decision Tree Structure")
plt.tight_layout()
plt.savefig("output_decision_tree.png", dpi=150)
plt.close()

importance = pd.Series(model.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(7, 4))
importance.plot(kind="barh", color="teal")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("output_feature_importance.png", dpi=150)
plt.close()

print("\nSaved: output_confusion_matrix.png, output_decision_tree.png, output_feature_importance.png")
