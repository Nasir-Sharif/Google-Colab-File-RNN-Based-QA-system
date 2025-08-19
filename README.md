# 🧠 RNN-Based Question Answering System

This repository contains an **RNN-based Question Answering (QA) System** built in **Google Colab** using **PyTorch**.  
The system trains on a custom dataset of question-answer pairs and predicts answers for unseen questions.

---

## 📑 Table of Contents
- [Introduction](#-introduction)  
- [Dataset](#-dataset)  
- [Plan of Action](#-plan-of-action)  
- [Steps](#-steps)  
- [Model Architecture](#-model-architecture)  
- [Training](#-training)  
- [Prediction](#-prediction)  
- [Results](#-results)  
- [Future Improvements](#-future-improvements)  
- [Author](#-author)  

---

## 📘 Introduction

A **Recurrent Neural Network (RNN)** is a type of neural network designed for **sequential data processing**.  
Unlike feedforward networks, RNNs have a **memory of past inputs** through recurrent connections.  
This makes them suitable for:

- Time series forecasting  
- Speech recognition  
- Text generation  
- Question answering ✅  

---

## 📊 Dataset

- File: `100_Unique_QA_Dataset.csv`  
- Contains **90 unique question-answer pairs**.  

**Example:**

| Question                     | Answer                                   |
|------------------------------|------------------------------------------|
| What is AI?                  | AI stands for Artificial Intelligence.   |
| Who is the father of Computer? | Charles Babbage.                        |

---

## 📝 Plan of Action

- Simple QA System  
- Dataset (90 samples)  
- Build RNN  
- Model Inferencing  

---

## 🛠 Steps

### 1. Load the Dataset
```
import pandas as pd

df = pd.read_csv("/content/100_Unique_QA_Dataset.csv")
df.head()
```
2. Preprocessing – Tokenization
```
def tokenizetion(text):
    text = text.lower()
    text = text.replace("?", "")

    text = text.replace("'", "")
    text = text.split()
    return text

print(tokenizetion("hello, 'I' am Adnan?"))
```
3. Build Vocabulary
```
vocab = {'<UNK>':0}

def build_vocab(row):
    tokenized_question = tokenizetion(row['question'])
    tokenized_answer = tokenizetion(row['answer'])
    merged_text = tokenized_question + tokenized_answer
    for token in merged_text:
        if token not in vocab:
            vocab[token] = len(vocab)

df.apply(build_vocab, axis=1)
print("Vocab Size:", len(vocab))
```
4. Convert Text → Numerical
```
def text_to_numerical_conversion(text, vocab):
    numerical_text = []
    for token in tokenizetion(text):
        if token in vocab:
            numerical_text.append(vocab[token])
        else:
            numerical_text.append(vocab['<UNK>'])
    return numerical_text

print(text_to_numerical_conversion("Where is Peshawar?", vocab))
```
5. Custom Dataset & DataLoader
```
import torch
from torch.utils.data import Dataset, DataLoader

class my_dataset(Dataset):
    def __init__(self, df, vocab):
        self.df = df
        self.vocab = vocab

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        numerical_question = text_to_numerical_conversion(self.df.iloc[index]['question'], self.vocab)
        numerical_answer = text_to_numerical_conversion(self.df.iloc[index]['answer'], self.vocab)
        return torch.tensor(numerical_question), torch.tensor(numerical_answer)

dataset = my_dataset(df, vocab)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
```
6. Model Architecture
```
import torch.nn as nn

class rnn_model(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim=50)
        self.rnn = nn.RNN(50, 64, batch_first=True)
        self.fc = nn.Linear(64, vocab_size)

    def forward(self, text):
        embedded_text = self.embedding(text)
        hidden_state, final_out = self.rnn(embedded_text)
        output = self.fc(final_out.squeeze(0))
        return output

model = rnn_model(len(vocab))
```
7. Training Loop
```
learning_rate = 0.01
epochs = 25
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(epochs):
    total_loss = 0
    for question, answer in dataloader:
        outputs = model(question)
        loss = loss_function(outputs, answer[0])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss}")
```
8. Prediction
```
def prediction(model, question, threshold=0.5):
    numerical_question = text_to_numerical_conversion(question, vocab)
    question_to_tensor = torch.tensor(numerical_question).unsqueeze(0)
    output = model(question_to_tensor)
    probs = torch.nn.functional.softmax(output, dim=1)
    value, predicted_index = torch.max(probs, 1)

    if value < threshold:
        print("I don't know")
    else:
        print("Predicted Answer:", list(vocab.keys())[predicted_index])

prediction(model, "What is the capital of France?")
```
## 📊 Results
Model trains for 25 epochs.

Loss decreases consistently.

Can predict simple answers from dataset.

### 🔮 Future Improvements
Use Seq2Seq Encoder-Decoder RNN for better QA.

Add Attention Mechanism.

Increase dataset size for better accuracy.

### 👨‍💻 Author
Nasir Sharif
GitHub Repo: Google-Colab-File-RNN-Based-QA-system
