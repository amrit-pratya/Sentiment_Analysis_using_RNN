# Movie Review Sentiment Analysis with RNN

This project implements a sentiment analysis model using a Recurrent Neural Network (RNN) in PyTorch to classify movie reviews as either positive or negative. The solution includes data loading, extensive text preprocessing, model training, evaluation, and an interactive web interface built with Gradio.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Preprocessing Steps](#preprocessing-steps)
- [Model Architecture](#model-architecture)
- [Training and Evaluation](#training-and-evaluation)
- [Interactive UI with Gradio](#interactive-ui-with-gradio)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)

## Project Overview
The goal of this project is to build a deep learning model that can accurately predict the sentiment (positive or negative) of a given movie review text. This is achieved by transforming text data into numerical representations and feeding them into an RNN.

## Dataset
The project utilizes the **IMDB Dataset**, which contains 50,000 movie reviews along with their corresponding sentiment labels (positive or negative).

## Features
- Data loading and initial exploration.
- Comprehensive text preprocessing pipeline (lowercasing, URL removal, punctuation removal, HTML tag removal, stop word removal, stemming).
- Text vectorization using TF-IDF.
- Sentiment classification using a custom-built RNN model in PyTorch.
- Model training and evaluation.
- Interactive web application using Gradio for real-time sentiment prediction.

## Preprocessing Steps
The raw movie review text undergoes several preprocessing steps to clean and standardize the data before model training:
1.  **Lowercasing**: Converts all text to lowercase.
2.  **URL Removal**: Removes URLs from the text using regular expressions.
3.  **Punctuation Removal**: Removes all punctuation marks.
4.  **HTML Tag Removal**: Strips any HTML tags present in the reviews.
5.  **Stop Word Removal**: Eliminates common English stop words (e.g., 'the', 'is', 'a') that do not carry significant sentiment.
6.  **Stemming**: Reduces words to their base or root form (e.g., 'running' -> 'run').

## Model Architecture
The sentiment analysis is performed using a simple Recurrent Neural Network (RNN) implemented with PyTorch:
-   **Input Layer**: Takes TF-IDF vectorized text as input.
-   **RNN Layer**: Processes sequences of input features. The model uses a single RNN layer with a hidden size of 120.
-   **Fully Connected Layer**: A linear layer that outputs a single value, which is then passed through a sigmoid activation to produce a probability of positive sentiment.

## Training and Evaluation
-   **Vectorization**: After preprocessing, movie reviews are converted into numerical feature vectors using `TfidfVectorizer` with a maximum of 5000 features.
-   **Data Splitting**: The dataset is split into training and testing sets (80% training, 20% testing).
-   **Loss Function**: `nn.BCELoss` (Binary Cross-Entropy Loss) is used, suitable for binary classification tasks.
-   **Optimizer**: `Adam` optimizer with a learning rate of 0.001.
-   **Epochs**: The model is trained for 10 epochs.
-   **Accuracy**: The model achieved an accuracy of approximately **85.58%** on the test set.

## Interactive UI with Gradio
A Gradio interface has been implemented to provide a user-friendly way to test the sentiment analysis model. Users can input any movie review text, and the application will return whether the sentiment is "Positive" or "Negative".

## Setup and Installation

To run this project, you will need a Python environment and the following libraries:

1.  **Clone the repository (if on GitHub) or open in Google Colab:**
    ```bash
    git clone <your-repo-link>
    cd <your-repo-name>
    ```

2.  **Install the required libraries:**
    ```bash
    pip install pandas nltk scikit-learn torch gradio
    ```

3.  **Download NLTK data:**
    The notebook automatically downloads `punkt` and `stopwords` data if not already present, but you can also do it manually:
    ```python
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    ```

## Usage

1.  **Run the Jupyter Notebook/Google Colab:** Execute all cells in the provided notebook (`sentiment_analysis_rnn.ipynb` or similar).
2.  **Launch Gradio Interface:** The last cell in the notebook will launch the Gradio web interface. A local URL and a public shareable URL will be provided.
3.  **Enter Text:** Open the Gradio link in your browser, type or paste a movie review into the text box, and press Enter (or click 'Submit' if a button is present). The sentiment prediction will be displayed.

Example:

*   **Input**: "This movie was absolutely fantastic, a true masterpiece!"
*   **Output**: "Positive"

*   **Input**: "I hated every minute of this film, it was a waste of time."
*   **Output**: "Negative"
