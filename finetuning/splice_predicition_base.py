import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import average_precision_score
from Finetuning_NT.splice_classes import SpliceDataset, splice_loss


#chromosome split
train_chroms = [f"chr{i}" for i in range(1, 17)]
val_chroms   = ["chr17", "chr18"]
test_chroms  = ["chr19", "chr20", "chr21", "chr22"]

#dataset splits
train_dataset = SpliceDataset(
    "/splice_dataset/",
    chromosomes=train_chroms
)

val_dataset = SpliceDataset(
    "/splice_dataset/",
    chromosomes=val_chroms
)

test_dataset = SpliceDataset(
    "/splice_dataset/",
    chromosomes=test_chroms
)

#dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=2
)

test_loader = DataLoader(
    test_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=2
)


#load the dataset
full_dataset = SpliceDataset("/splice_dataset/")
indices = list(range(500))
dataset = Subset(full_dataset, indices)

#tokenizer and base model
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModel.from_pretrained(MODEL_NAME)

#freeze the base model and train only the splice head (FEATURE EXTRACTION)

#define the NTsplicehead class
class NTSpliceHead(nn.Module):
    def __init__(self, base_model, hidden_dim=1280, num_classes=18):
        super().__init__()
        self.encoder = base_model #outputs the representations for the head, backbone
        self.classifier = nn.Linear(hidden_dim, num_classes) #splice head (1280, 18)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.encoder(input_ids=input_ids,
                               attention_mask=attention_mask)

        token_embeddings = outputs.last_hidden_state
        #classifier on each token unlike promoter where only cls repr was used (1 token)
        logits = self.classifier(token_embeddings)    # (B, 1000, hidden_dim)

        #reshape for nu level prediciton
        logits = logits.view(token_embeddings.size(0), token_embeddings.size(1), 6, 3)

        return logits # (B, 1000, 6, 3)


#make a dataloader
loader = DataLoader(dataset=dataset,batch_size=2,shuffle=True,num_workers=2)


#define model, optimizer
model = NTSpliceHead(base_model=base_model)
#freeze the model weights
for param in model.encoder.parameters():
    param.requires_grad = False

# for param in model.classifier.parameters():
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=3e-4)

#NT tokenizes string directly, in the splice dataset string is converted to int, so revert it
int_to_base = {0: "A", 1: "C", 2: "G", 3: "T"}

def decode_sequence(seq):
    return "".join(int_to_base[i.item()] for i in seq)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)



#add evaluation metric functions, accuracy, PR-AUC
#metrics will be computed where the loss_mask == 1
def flatten_masked(logits, labels, loss_mask):
    """
    convert B,1000,6,3 into N,3 using loss mask
    """

    logits = logits.view(-1,3) #each nucleotide has 3 predictions
    labels = labels.view(-1) #actual label for the nucleotide
    mask = loss_mask.view(-1) > 0 #filters the entries

    return logits[mask], labels[mask] #passed into the loss function

def masked_accuracy(logits, labels, loss_mask):
    logits, labels = flatten_masked(logits, labels, loss_mask)
    preds = torch.argmax(logits, dim=-1) #highest prob
    return (preds==labels).float().mean().item()

def splice_pr_auc(logits, labels, loss_mask):
    logits,labels = flatten_masked(logits, labels, loss_mask)

    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    labels = labels.cpu().numpy()

    acceptor_auc = average_precision_score(
        (labels == 1).astype(int),
        probs[:,1])

    donor_auc = average_precision_score((labels == 2).astype(int),probs[:,2])
    return acceptor_auc, donor_auc

def evaluate(model, loader, device, max_batches=5):
    model.eval()

    losses = []
    accs = []
    acceptor_aucs = []
    donor_aucs = []

    with torch.no_grad():
        for i,batch in enumerate(tqdm(loader)):
            if i >= max_batches:
                break
            sequences = batch["sequence"]
            labels = batch["labels"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            dna_strings = [decode_sequence(seq) for seq in sequences]

            # tokenize
            inputs = tokenizer(dna_strings, padding=False,
                               truncation=False, return_tensors="pt",
                               add_special_tokens=False)  # to keep token len limited to 1000

            inputs = {k: v.to(device) for k, v in inputs.items()}

            # forward
            logits = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask")
            )

            loss = splice_loss(logits, labels, loss_mask)
            losses.append(loss.item())

            assert logits.shape[:2] == labels.shape[:2], "Token-label mismatch"

            accs.append(masked_accuracy(logits, labels, loss_mask))

            a_auc, d_auc = splice_pr_auc(logits, labels, loss_mask)
            acceptor_aucs.append(a_auc)
            donor_aucs.append(d_auc)

    print("\nEvaluation")
    print(f"Loss        : {np.mean(losses):.4f}")
    print(f"Accuracy    : {np.mean(accs):.4f}")
    print(f"Acceptor AUC: {np.mean(acceptor_aucs):.4f}")
    print(f"Donor AUC   : {np.mean(donor_aucs):.4f}\n")
    model.train()


#training loop for one epoch
def train_one_epoch(model, optimizer, loader, device):
    model.train()
    epoch_loss = 0

    for batch in tqdm(loader):

        sequences = batch["sequence"]
        labels = batch["labels"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        #decode int to dna string
        dna_strings = [decode_sequence(seq) for seq in sequences]

        #tokenize
        inputs = tokenizer(dna_strings, padding=False,
                           truncation=False, return_tensors="pt",
                           add_special_tokens=False) #to keep token len limited to 1000

        inputs = {k: v.to(device) for k, v in inputs.items()}

        # forward
        logits = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask")
        )

        # loss
        loss = splice_loss(logits, labels, loss_mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)

print("Evaluation before training")
evaluate(model, val_loader, device)

print("Training the model")
EPOCHS = 1
for epoch in range(EPOCHS):
    train_loss = train_one_epoch(model, optimizer, train_loader, device)
    print(f"\nEpoch {epoch + 1} finished | Avg loss: {train_loss:.4f}")

    print(f"Validation")
    evaluate(model, val_loader, device)

print("Final test evaluation")
evaluate(model, test_loader, device)


train_one_epoch(model, optimizer, loader, device)





