#torch dataset to load the .npz samples and return sequences, labels, loss_mask
import os
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader




class SpliceDataset(Dataset):
    def __init__(self,dataset_path, chromosomes=None):
        super().__init__()
        self.samples = [] #list
        self.chromosomes = chromosomes

        def is_primary_chrom(chrom):
            if chrom.startswith("chr"):
                base = chrom.replace("chr","")
                return base.isdigit() or base in ["X", "Y"]
            return False

        pos_dir = os.path.join(dataset_path,"positives") #positive samples
        neg_dir = os.path.join(dataset_path, "negatives") #negative samples

        all_files = ([os.path.join(pos_dir,f) for f in os.listdir(pos_dir)] +
                     [os.path.join(neg_dir,f) for f in os.listdir(neg_dir)])

        for path in all_files:
            data = np.load(path,allow_pickle=True)
            chrom = data["chrom"].item().strip()

            #non primary contig filter
            if not is_primary_chrom(chrom):
                continue

            #train, val, test filter
            if self.chromosomes is not None and chrom not in self.chromosomes:
                continue

            self.samples.append(path)


        #nucleotide encoding, different from tokenization used in promoter tasks prev
        self.base_to_int ={
            "A":0,
            "C":1,
            "G":2,
            "T":3,
        }

    def __len__(self):
        return len(self.samples)

    def encode_sequence(self,sequence):
        """convert DNA to integer tensors
        for every char in the sequence, extract the value associated with that char in the dictionary"""
        return torch.tensor([self.base_to_int[b] for b in sequence],dtype=torch.long)

    def __getitem__(self, idx):

        data = np.load(self.samples[idx],allow_pickle=True)

        chrom = data["chrom"].item().strip()
        sequence = data["sequence"].item()
        labels = data["labels"]
        loss_mask = data["loss_mask"]

        sequence = self.encode_sequence(sequence)
        ###reshape###
        labels = torch.tensor(labels,dtype=torch.long).view(1000,6)
        loss_mask = torch.tensor(loss_mask,dtype=torch.float32).view(1000,6)

        return {
            "sequence":sequence,
            "labels":labels,
            "loss_mask":loss_mask,
            "chrom": chrom
        }

# batch = next(iter(loader))
# print(batch["sequence"].shape)
# print(batch["labels"][0].shape)
# print(f"labels:",batch["labels"][0].view(-1))
# print(batch["loss_mask"].shape)
# print(batch["loss_mask"][0].sum()) #accessing sum of loss_mask for one sample of the batch

#reshape the labels as NT doesn't embed on nucleotide/base level
#model head predicts per token level, not per base
#so regroup the 6000 bp into sets of 6 each for embedding
#each row -> one NT token, therefore (1000,6),NT splice head predicts 3-way probabilities
# for each of the 6 positions. Hence, 18 total prediction for each of the tokens

#define a custom loss function to account for the context window by using loss_mask
def splice_loss(logits,labels,loss_mask):
    """
    :param logits: (B,1000,6,3)
    :param labels: (B,1000,6)
    :param loss_mask: (B,1000,6)
    Compute loss per nucleotide → mask edges → normalize by valid bases
    """

    #flatten at per nucleotide level for cross entropy format
    logits = logits.view(-1,3) #B*1000*6, 3
    labels = labels.view(-1)   #B*1000*6
    loss_mask = loss_mask.view(-1) #B*1000*6

    #cross_entropy
    criterion = torch.nn.CrossEntropyLoss(reduction='none') #no aggregation rn
    loss = criterion(logits,labels)

    #apply loss mask on the loss
    loss = loss * loss_mask

    final_loss = torch.sum(loss) / torch.sum(loss_mask)

    return final_loss


##define a dummy model for pre NT checks
class SpliceDummy(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()

        #embed the nucleotides
        self.embedding = nn.Embedding(4,
                                      hidden_dim)

        #splice head
        self.splice_head = nn.Linear(hidden_dim, 6*3)

    def forward(self, sequences):

        B = sequences.shape[0] #get the batch size
        #embedding
        x = self.embedding(sequences) #1000 samples of 6 nucleotides represented by 32 embed dim each
        #group the tokens into 6 nucleotides
        x = x.view(B,1000,6,-1)
        #average over the token embeddings, why?
        #We took the mean because the splice head expects one vector per token, and mean is the simplest legal way to reduce 6 vectors into one
        token_repr = x.mean(dim=2) # (B, 1000, hidden_dim)
        #splice head
        logits = self.splice_head(token_repr)
        #reshape to (B,1000,6,3)
        #We can map one vector to 3 outputs per nucleotide because the splice head expands the vector into 18 logits,
        # and each group of 3 logits corresponds to one nucleotide.
        logits = logits.view(B,1000,6,3)

        return logits

