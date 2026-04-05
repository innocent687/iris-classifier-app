import pickle
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# Load data and train model
iris = load_iris()
X, y = iris.data, iris.target
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Save the model
with open('models/iris_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")