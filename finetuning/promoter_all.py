import torch
import pandas as pd
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler


#tf stands for transformer
#load the parquet files and ready them for hugging face pipelines
train = pd.read_parquet("../data/promoter_all/train.parquet") #30000
test = pd.read_parquet("../data/promoter_all/test.parquet") #1584

# print(len(train))
# print(len(test))
# print(train.isnull().sum())
# print(train.isnull().any())

#wrap the parquet files into a datasets.Dataset object for HF pipelines
dataset = load_dataset("parquet",
                       data_files={"train": "../data/promoter_all/train.parquet",
                                   "test": "../data/promoter_all/test.parquet"
                                   }
                       )

# print(dataset["train"].features)
# print(len(dataset["train"]["sequence"][0])) #len of seq = 300
print("HF train rows:", len(dataset["train"]))
print("HF test rows:", len(dataset["test"]))

#check class imbalance
from collections import Counter
labels = dataset['train']['label']
print(Counter(labels)) #Counter({1: 15050, 0: 14950})

#load the 500M Human Reference model (probing mode)
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"

#load NT weights and Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(
    MODEL_NAME,
    output_hidden_states=True #required for probing
)

#check sequence length
# train_seqs = dataset["train"]["sequence"]
# #check sequence lengths for padding
# seq_lengths = [len(s) for s in train_seqs]
# print(f"Sequence lengths - Min: {min(seq_lengths)}, Max: {max(seq_lengths)}, Mean: {np.mean(seq_lengths):.1f}")
# print(f"Tokenizer max length: {tokenizer.model_max_length}")

device = "cuda " if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

#probing config
PROBE_LAYER = 10 #intermediate depth, mentioned in the paper
POOLING = "mean" #mean pooling
BATCH_SIZE = 8

#embedding
def embed_sequences(sequences, BATCH_SIZE=8):
    all_embeddings = []
    #batch loop
    for i in tqdm(range(0, len(sequences), BATCH_SIZE)): #30000, 8
        batch_sequences = sequences[i:i+BATCH_SIZE]

        #tokenization
        inputs = tokenizer(batch_sequences, padding=True, truncation=True, return_tensors="pt").to(device)
        # print(inputs) #tokenized input #(batch_size, num_tokens) = (8, ~50)

        with torch.no_grad():
            outputs = model(**inputs) #takes input_id and attention_mask, key value pairs are unpacked by ** operator
            # outputs = model(input_ids=tensor_data, attention_mask=tensor_mask) #manual way of above
            hidden_states = outputs.hidden_states #tuple of hidden states from all layers(num_layers + 1), embedding layer = 0, tf layers from 1 to N
            # hidden_states = outputs.last_hidden_state #final layer only

            layer_repr = hidden_states[PROBE_LAYER] #(Batch=8 , Tokens=50, Dimension of the token=1024)

            if POOLING == "mean": #tf outputs one vector for each layer, but downstream tasks require one sequence representation
                pooled = layer_repr.mean(dim=1) #average over all tokens, (8, 1024)
            elif POOLING == "cls":
                pooled = layer_repr[:, 0, :] #first token i.e. cls token indexed at 0
            else:
                raise ValueError("Unknown pooling method")

        all_embeddings.append(pooled.cpu().numpy()) #(batch_size, D)

    embeddings = np.vstack(all_embeddings) #concatenate all batches
    print("Final embedding shape:", embeddings.shape) #num_sequences, hidden_dim

    return embeddings #probing feature matrix

#train and test seq
train_seqs = dataset["train"]["sequence"]
test_seqs = dataset["test"]["sequence"]

#extract embeddings
x_train = embed_sequences(train_seqs, BATCH_SIZE=BATCH_SIZE)
x_test = embed_sequences(test_seqs, BATCH_SIZE=BATCH_SIZE)


#Classifier model to predict promoter or not

#load the labels
y_train = np.array(dataset["train"]["label"])
y_test = np.array(dataset["test"]["label"])

#standardize the embeddings for logistic regression
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#probing classifier
#logisitc regression

probe = LogisticRegression(
    penalty="l2",
    max_iter=1000,
    n_jobs=-1,
    class_weight="balanced",
)
#training
probe.fit(x_train_scaled, y_train)

#prediction on the test set
y_pred = probe.predict(x_test_scaled)

#compute MCC score
from sklearn.metrics import matthews_corrcoef
mcc = matthews_corrcoef(y_test, y_pred)
print(f"Promoter-all MCC: {mcc:.4f}")



