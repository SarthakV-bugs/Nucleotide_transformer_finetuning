##implementing paper accurate IA3 fine-tuning on the promoter task

#Full fine-tuning on the promoter task
#all the weight matrices are updated, 100% updation 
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
                       data_files={"train": "data/promoter_all/train.parquet",
                                   "test": "data/promoter_all/test.parquet"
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
    def __init__(self, base_model, hidden_dim=1280, num_classes=2):
        super().__init__()
        self.encoder = base_model
        
        # Freeze all encoder weights - IA3 doesn't update base model
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # Add IA3 scaling layers to attention and feed-forward layers
        self.ia3_layers = nn.ModuleDict()
        num_layers = len(self.encoder.encoder.layer)
        
        for i in range(num_layers):   #important to take cls representation after scaling is applied at each layer
            # IA3 for attention output
            self.ia3_layers[f"attention_{i}"] = IA3Layer(hidden_dim)
            # IA3 for feed-forward output
            self.ia3_layers[f"ffn_{i}"] = IA3Layer(hidden_dim)
        
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

        # Use last hidden state and apply IA3 scaling
        hidden_states = outputs.last_hidden_state
        cls_repr = hidden_states[:, 0, :] #cls token
        
        # Apply IA3 scaling from all layers to the representation
        num_layers = len(self.encoder.encoder.layer)
        for i in range(num_layers):
            cls_repr = self.ia3_layers[f"attention_{i}"](cls_repr)
            cls_repr = self.ia3_layers[f"ffn_{i}"](cls_repr)
        
        logits = self.classifier(cls_repr)

        return logits

#memory inefficent, the tokenizer tokenizes all the sequences and bloats the RAM
# def dataloader(seqs, labels, batch_size):
#
#     enc = tokenizer(seqs, padding=True, truncation=True, return_tensors="pt")
#     dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
#
#     return DataLoader(dataset, batch_size=batch_size, shuffle=True)
#
# train_loader = dataloader(train_seqs, y_train, batch_size=8)
# test_loader  = dataloader(test_seqs,  y_test,  batch_size=8)


#memory efficient tokenization
class PromoterDataset(Dataset):
    """Custom dataset that tokenizes sequences on demand"""

    def __init__(self, sequence, labels, tokenizer, max_length=300):
        self.sequence = sequence
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequence)

    def __getitem__(self, idx):
        """called each time a sample is retrieved, tokenizes one sequence"""
        sequence = self.sequence[idx]
        label = self.labels[idx]

        #tokenize each sequence
        encoding = self.tokenizer(sequence,
                                  truncation=True,
                                  max_length = self.max_length,
                                  padding='max_length', #pad to 300 tokens
                                  return_tensors="pt",)

        return {
            "input_ids": encoding["input_ids"].squeeze(0), #remove batch dimension
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }

#define datasets
train_dataset = PromoterDataset(train_seqs, y_train, tokenizer)
test_dataset = PromoterDataset(test_seqs, y_test, tokenizer)
val_dataset = PromoterDataset(val_seqs, y_val, tokenizer)

#dataloaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

#training loop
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
        labels = batch["label"].to(device)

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
            labels = batch["label"].to(device)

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
        labels = batch["label"].to(device)

        logits = model(input_ids, attention_mask)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy()) #move the labels to cpu first

test_mcc = matthews_corrcoef(all_labels, all_preds)
print("Fine-tuned Promoter-all MCC:", test_mcc)



