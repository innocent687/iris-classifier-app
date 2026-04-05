import pickle
import gradio as gr
import numpy as np

# Load the model when the app starts
with open('models/iris_model.pkl', 'rb') as f:
    model = pickle.load(f)


# Define the prediction function
def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    # Convert inputs to numpy array and reshape for prediction
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]

    # Map the numeric prediction to the species name
    species_map = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}
    return species_map[prediction]


# Define the input components
inputs = [
    gr.Number(label="Sepal Length (cm)"),
    gr.Number(label="Sepal Width (cm)"),
    gr.Number(label="Petal Length (cm)"),
    gr.Number(label="Petal Width (cm)")
]

# Create the Gradio interface
demo = gr.Interface(
    fn=predict_iris,
    inputs=inputs,
    outputs=gr.Textbox(label="Predicted Species"),
    title="Iris Flower Classifier",
    description="Enter the measurements of the iris flower to predict its species."
)

# Required for AWS deployment
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)