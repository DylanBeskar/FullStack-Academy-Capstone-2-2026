import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nltk
from pathlib import Path
from nltk.corpus import stopwords

# Get the location of the data
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
raw_files = {"train": DATA_DIR / 'complaints_train.csv', "test": DATA_DIR / 'complaints_test.csv'}
processed_file = {"train": DATA_DIR / 'processed_complaints_train.csv', "test": DATA_DIR / 'processed_complaints_test.csv'}

# Function which preprocesses the text within the data
def process_text(text):

    # Lowercase all text
    text = text.lower()

    # Tokenize the text
    tokenized_text = text.split()

    # Remove stopwords from the text
    tokenized_text = [word for word in tokenized_text if word not in stopwords.words("english")]

    return " ".join(tokenized_text)


if __name__ == "__main__":

    # Load both the train and test data
    train_df =  pd.read_csv(raw_files['train'])
    test_df = pd.read_csv(raw_files['test'])

    # Download stopwords from nltk
    nltk.download('stopwords')

    # Apply the preprocessing steps unto the data
    train_df["processed_complaint_text"] = train_df["complaint_text"].apply(process_text)
    test_df["processed_complaint_text"] = test_df["complaint_text"].apply(process_text)

    # Encode categorical variables
    categorical_variables = ["channel", "category", "priority", "region"]
    train_df= pd.concat([train_df, pd.get_dummies(train_df[categorical_variables])], axis=1)
    test_df= pd.concat([test_df, pd.get_dummies(test_df[categorical_variables])], axis=1)

    ##############################################################################################################
    # Note: 
    # Due to the nature of the data and the importance of the data in training an Deep Learning Model, 
    # there will be no alteration of the data to handle the imbalanced nature of the dataset. 
    # The data imbalance isn't to severe, so its impact on training a deep learning model should be minimal.
    ##############################################################################################################

    # Save the data
    train_df.to_csv(processed_file['train'])
    test_df.to_csv(processed_file['test'])

