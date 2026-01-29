import torch
import pandas as pd
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef
import random

# reproducibility across the different libraries
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# load dataset
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "data/promoter_all/train.parquet",
        "test": "data/promoter_all/test.parquet"
    }
)

print("HF train rows:", len(dataset["train"]))
print("HF test rows:", len(dataset["test"]))

train_seqs = dataset["train"]["sequence"]
test_seqs = dataset["test"]["sequence"]

y_train = np.array(dataset["train"]["label"])
y_test = np.array(dataset["test"]["label"])

# load model (probing mode)
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(
    MODEL_NAME,
    output_hidden_states=True
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

# probing config
LAYERS = [5, 8, 10, 12, 15]
POOLING = "mean"
BATCH_SIZE = 8

# embedding for all layers in one pass
def embed_sequences_all_layers(sequences, layers, BATCH_SIZE=8):
    embeddings = {layer: [] for layer in layers}

    for i in tqdm(range(0, len(sequences), BATCH_SIZE)):
        batch_sequences = sequences[i:i + BATCH_SIZE]

        inputs = tokenizer(
            batch_sequences,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            hidden_states = outputs.hidden_states

            for layer in layers:
                layer_repr = hidden_states[layer]

                if POOLING == "mean":
                    pooled = layer_repr.mean(dim=1)
                elif POOLING == "cls":
                    pooled = layer_repr[:, 0, :]
                else:
                    raise ValueError("Unknown pooling method")

                embeddings[layer].append(pooled.cpu().numpy())

    for layer in layers:
        embeddings[layer] = np.vstack(embeddings[layer])
        print(f"Layer {layer} embedding shape:", embeddings[layer].shape)

    return embeddings

# extract embeddings once
print("Extracting train embeddings")
train_embeddings = embed_sequences_all_layers(train_seqs, LAYERS, BATCH_SIZE)

print("Extracting test embeddings")
test_embeddings = embed_sequences_all_layers(test_seqs, LAYERS, BATCH_SIZE)

# layer-wise probing
results = {}

for layer in LAYERS:
    print(f"\nPromoter-all layer: {layer}")

    x_train = train_embeddings[layer]
    x_test = test_embeddings[layer]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    probe = LogisticRegression(
        penalty="l2",
        max_iter=1000,
        n_jobs=-1,
        class_weight="balanced"
    )

    probe.fit(x_train_scaled, y_train)
    y_pred = probe.predict(x_test_scaled)

    mcc = matthews_corrcoef(y_test, y_pred)
    results[layer] = mcc

    print(f"Layer {layer} MCC: {mcc:.4f}")

print("\nLayer sweep results (Promoter-all, NT-500M)")
for layer, mcc in results.items():
    print(f"Layer {layer}: MCC = {mcc:.4f}")
