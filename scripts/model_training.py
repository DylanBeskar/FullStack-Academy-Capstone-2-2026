# Import everything needed from pytorch
import torch
from torch import nn
from torch.functional import F
from torch.utils.data import DataLoader, TensorDataset

# Import everything else
import os
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, multilabel_confusion_matrix, ConfusionMatrixDisplay

# Get the location of the data
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
processed_file = {"train": DATA_DIR / 'processed_complaints_train.csv', "test": DATA_DIR / 'processed_complaints_test.csv'}

# Set up device
device = "cuda" if torch.cuda.is_available() else "cpu"


# Class which creates a Feed Forward Neural Network to classify complaints
class ComplaintClassifier(nn.Module):
    def __init__(self, input_features, hidden_features, hidden_layers, output_features):
        super().__init__()

        # Create the input layer to recieve the initial vectors
        self.input_layer = nn.Linear(input_features, hidden_features)

        # Create a group of different hidden layers.
        self.hidden_layers = nn.ModuleList([
            nn.Linear(hidden_features, hidden_features) for i in range(hidden_layers)
        ])

        # Set up an activation function to be used after each hidden layer
        self.activation_function = nn.ReLU()

        # Set up a linear layer and softmax function as a singular output layer
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_features, output_features),
            # nn.Softmax()
        )

    def forward(self, x):
        x = self.input_layer(x)
        for hidden_layer in self.hidden_layers:
            x = hidden_layer(x)
            x = self.activation_function(x)
        return self.output_layer(x)


# Prepare Data function which prepares the data for training
def prepare_data(df, encoder, cols):

    # Get the X and y tensors from the dataframe
    X_tensor = torch.tensor(encoder.encode(list(df["processed_complaint_text"])))
    y_tensor = torch.tensor(df[[f"category_{text}" for text in cols]].values, dtype=torch.float32)

    # Create a dataset with the X and y tensor
    tensor_dataset = TensorDataset(X_tensor, y_tensor)
    dataset = DataLoader(tensor_dataset, batch_size=32)

    return dataset


# Calculate the accuracy between the true and predicted values
def calculate_accuracy(y, y_pred):
    return ((y.argmax(dim=1) == y_pred.argmax(dim=1)).sum()/len(y)).item()


# A Function which trains the AI model on the training data.
def train(data, model, optimizer, criterion):
    total_loss = 0
    total_accuracy = 0
    total_passes = 0

    for X, y in data:
        total_passes += 1
        X, y = X.to(device), y.to(device)

        # Get the predicted values and calculate metrics
        y_pred = model(X)

        loss = criterion(y_pred.to(torch.float32), y.to(torch.float32))
        accuracy = calculate_accuracy(y, F.softmax(y_pred, dim=1))

        # Preform backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_accuracy += accuracy
        total_loss += loss.item()

    return model, total_accuracy/total_passes, total_loss/total_passes

def save_model(model):
    # Saves the weights of the model to be used later

    if not os.path.exists(BASE_DIR / "models"):
        os.mkdir(BASE_DIR / "models")

    torch.save(model.state_dict(), BASE_DIR / "models" /"complaint_classifier.pth")


# Test Function which tests the model on the test dataset
def test(model, data, criterion):
    model.eval()

    predictions = []
    targets = []
    total_accuracy = 0
    total_loss = 0
    total_passes = 0

    with torch.no_grad():

        for X, y in data:
            # Prepare X and y
            X, y = X.to(device), y.to(device)

            # Get metrics
            y_pred = model(X)
            total_loss += criterion(y_pred.to(torch.float32), y.to(torch.float32)).item()
            y_pred = F.softmax(y_pred, dim=1)
            total_accuracy += calculate_accuracy(y, F.softmax(y_pred, dim=1))
            total_passes += 1

            # Get targets and predictions
            targets += y.to("cpu").squeeze(dim=1).tolist()
            out = torch.zeros_like(y_pred, dtype=torch.float32)
            idx = y_pred.argmax(dim=1, keepdim=True)
            predictions += out.scatter_(1, idx, 1.0).tolist()

    return predictions, targets, total_accuracy/total_passes, total_loss/total_passes


if __name__ == "__main__":

    # Load both the train and test data
    train_df =  pd.read_csv(processed_file['train'])
    test_df = pd.read_csv(processed_file['test'])

    cols = train_df["category"].value_counts().index

    # Load encoder model from sentence transformers
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Create the test and train datasets
    train_dataset = prepare_data(train_df, encoder, cols)
    test_dataset = prepare_data(test_df, encoder, cols)

    # Set up the model for training
    epochs = 10
    model = ComplaintClassifier(384, 512, 5, 8).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)

    # Training Loop
    for epoch in range(epochs):
        model, accuracy, loss = train(train_dataset, model, optimizer, criterion)
        print(f"Epoch: {epoch + 1}  |  Accuracy: {(100 * accuracy):.2f}%  |  Loss: {loss:.4f}")

    # Test the model.
    pred, target, accuracy, loss = test(model, test_dataset, criterion)
    print(f"Test Accuracy: {(100 * accuracy):.2f}%  |  Test Loss: {loss:.4f}")

    # Display classification report and confusion matrix
    report = classification_report(target, pred)
    print("Classification Report")
    print(report)
    print("Confusion Matrix")
    conf_matrix = multilabel_confusion_matrix(target, pred)

    fig, axes = plt.subplots(1, 8, figsize=(12, 4))
    for i, (matrix) in enumerate(conf_matrix):
        disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=[0, 1])
        disp.plot(ax=axes[i], colorbar=False)

    plt.tight_layout()
    plt.show()

    save_model(model)