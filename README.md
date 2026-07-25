# Next-Word Prediction Using LSTM (Learning Project)

This repository contains my learning project for building a Next-Word Prediction system using Recurrent Neural Networks (RNNs) with **Long Short-Term Memory (LSTM)** layers. The model is trained on the text of Shakespeare's *Hamlet* to learn word sequences and generate predictions.

The primary focus of this project was **educational**—specifically to understand sequence preprocessing, train recurrent architectures in Keras/TensorFlow, and analyze deep learning behaviors like overfitting and regularization.

---

## 📚 What I Learned (Key Concepts)

Through building and iterating on this project, I explored several core concepts in Natural Language Processing and Deep Learning:

### 1. Data Preprocessing for Text
* **Tokenization:** Converting text to lowercase and mapping words to unique integer tokens using Keras `Tokenizer`.
* **N-Gram Sequence Generation:** Creating running sub-sequences of words (e.g., `"to be or"` $\rightarrow$ `"to be or not"`) to prepare the model for sequential prediction.
* **Padding:** Padded the input sequences using `pad_sequences` to ensure uniform length (`maxlen=max_sequence_len - 1`) before passing them to the model.

### 2. Overfitting & Model Capacity
* **Understanding Overfitting:** I observed how training accuracy reached **~75%** while validation accuracy remained low (~5.8%). In a next-word prediction task on a small dataset (like a single play), a high-capacity model will simply memorize the text word-for-word rather than learning general English grammar.
* **Memorization vs. Generalization:** Since the model memorizes the training lines, it can perfectly complete famous quotes (like predicting `"be"` after `"To be or not to"`) only if those sequences were present during training.

### 3. Regularization Techniques
* **Dropout:** Randomly disabling neurons during training to prevent the network from over-relying on specific word pathways, encouraging better generalization.
* **Early Stopping:** Implemented `EarlyStopping` callbacks to monitor validation loss and stop training automatically when validation error begins to rise.

### 4. Architectural Alternatives (LSTM vs. GRU)
* Compared **LSTM** and **GRU** recurrent architectures:
  * LSTMs maintain both a cell state and hidden state (3 gates), making them slightly better for long-term memory.
  * GRUs merge these states (2 gates), resulting in a simpler model with fewer parameters that trains faster and is less prone to overfitting on small datasets.

---

## 📂 Project Structure

```text
├── experiments.ipynb   # Jupyter Notebook containing all modeling, training, & testing
├── app.py              # Streamlit web application interface for interactive testing
├── requirements.txt    # Python library dependencies
├── hamlet.txt          # Raw text of Shakespeare's Hamlet (Gutenberg corpus)
├── tokenizer.pickle    # Pickled Keras Tokenizer
└── next_word_lstm.h5   # Trained LSTM model weights
```

---

## 🚀 How to Run the Project

### 1. Setup Environment
Clone the repository and navigate to the project directory:
```bash
git clone <your-repository-url>
cd next-word-prediction-using-LSTM
```

Create and activate a Python virtual environment (e.g., using `conda` or `venv`):
```bash
# Using conda
conda create -n myenv python=3.12
conda activate myenv
```

### 2. Install Dependencies
Install the required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Run the App
Launch the Streamlit interface to test predictions interactively:
```bash
streamlit run app.py
```

---

## 🔮 Future Learning Goals
To expand on what I have learned here, I plan to:
1. **Train on a Larger Corpus:** Use the complete NLTK Gutenberg library to teach the model a broader general vocabulary.
2. **Experiment with GRUs:** Implement a GRU model to measure the training speedup and compare prediction outputs.
3. **Use Pre-trained Embeddings:** Integrate GloVe or Word2Vec word representations instead of training an embedding layer from scratch.
