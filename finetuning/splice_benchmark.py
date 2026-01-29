#prediction of splice sites using huggingface transformers and the dataset from parquet files
#load the dataset
import numpy as np
import torch
from datasets import load_dataset, Dataset
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from torch import nn
from tqdm import tqdm

#loading the dataset
dataset = load_dataset("parquet",
                          data_files={"train": "data/splice_all/train.parquet",
                                        "test": "data/splice_all/test.parquet"
                                        }
                            )
print("HF train rows:", len(dataset["train"]))
print("HF test rows:", len(dataset["test"]))
#extract the sequences & labels
train_seqs = list(dataset["train"]["sequence"])
y_train = np.array(dataset["train"]["label"])
#split the train_seqs into a train + validation set
train_seqs, val_seqs, y_train, y_val = train_test_split(train_seqs, y_train,
                                                        test_size=0.1, stratify=y_train, #keep same class proportion in both splits
                                                        random_state=42)
#test sequence
test_seqs = list(dataset["test"]["sequence"])
y_test = np.array(dataset["test"]["label"])             

print(f"train, test, val", {len(train_seqs), len(test_seqs), len(val_seqs)})

#tokenizer and base model
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModel.from_pretrained(MODEL_NAME) #no intermediate layer representations
#IA3 implementation - Infused Adapter by Inhibiting All other updates
class IA3Layer(nn.Module):
    """IA3 scaling layer - element-wise multiplication with learned parameters"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_dim))
    
    def forward(self, x):
        return x * self.scale
    
#fine-tuning custom model with IA3
class NTClassifier(nn.Module):
    def __init__(self, base_model, hidden_dim=1280, num_classes=3):
        super().__init__()
        self.encoder = base_model
        
        # Freeze all encoder weights - IA3 doesn't update base model
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # IA3 layers
        self.ia3_layers = nn.ModuleDict()
        num_layers = len(self.encoder.encoder.layer)
        
        for i in range(num_layers):   #important to take cls representation after scaling is applied at each layer
            # IA3 for attention output
            self.ia3_layers[f"attention_{i}"] = IA3Layer(hidden_dim)
            # IA3 for feed-forward output
            self.ia3_layers[f"ffn_{i}"] = IA3Layer(hidden_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, num_classes)
        )
    
    def forward(self, input_ids, attention_mask):
        # Get embeddings from base model
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        
        hidden_states = outputs.hidden_states  # Tuple of layer outputs
        
        # Apply IA3 scaling at each layer
        for i in range(len(hidden_states)-1):
            layer_output = hidden_states[i+1]  # Skip embedding layer
            # Apply IA3 to attention output
            layer_output = self.ia3_layers[f"attention_{i}"](layer_output)
            # Apply IA3 to feed-forward output
            layer_output = self.ia3_layers[f"ffn_{i}"](layer_output)
        
        # Take CLS token representation from the last layer
        cls_representation = hidden_states[-1][:, 0, :]  # Assuming CLS token is at position 0
        
        # Classification head
        logits = self.classifier(cls_representation)
        
        return logits
    
#custom splice dataset class
class SpliceDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length=512):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        enc = self.tokenizer(seq,
                             padding='max_length',
                             truncation=True,
                             max_length=self.max_length,
                             return_tensors="pt")
        
        item = {key: val.squeeze(0) for key, val in enc.items()}  # remove batch dimension
        item['labels'] = torch.tensor(label, dtype=torch.long)
        
        return item
#create datasets
train_dataset = SpliceDataset(train_seqs, y_train, tokenizer)
test_dataset = SpliceDataset(test_seqs, y_test, tokenizer)
val_dataset = SpliceDataset(val_seqs, y_val, tokenizer)

#create dataloaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

#training setup
device = "cuda" if torch.cuda.is_available() else "cpu"

model = NTClassifier(base_model).to(device)
criterion = nn.CrossEntropyLoss()

# Only optimize IA3 parameters and classifier - base model is frozen
trainable_params = list(model.ia3_layers.parameters()) + list(model.classifier.parameters())
optimizer = torch.optim.AdamW(
    trainable_params,
    lr=1e-3  #Higher LR for adapter layers since they're not pre-trained, unlike the frozen base model
)

EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    #training phase
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Training"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
    avg_train_loss = train_loss / len(train_loader)

    #validation phase
    model.eval()
    val_loss = 0
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} - Validation"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            val_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    avg_val_loss = val_loss / len(val_loader)
    val_mcc = matthews_corrcoef(val_labels, val_preds)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"  Train Loss: {avg_train_loss:.4f}")
    print(f"  Val Loss: {avg_val_loss:.4f}")
    print(f"  Val MCC: {val_mcc:.4f}\n")

#model evaluation on held out test dataset
print(f"Evaluating on the test set")
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Testing"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_mcc = matthews_corrcoef(all_labels, all_preds)
print("Fine-tuned Splice IA3 MCC:", test_mcc)