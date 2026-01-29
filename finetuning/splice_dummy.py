import torch
from torch.utils.data import DataLoader
from Finetuning_NT.splice_classes import SpliceDataset, SpliceDummy, splice_loss

#load the dataset
dataset = SpliceDataset("/splice_dataset/")

#make a dataloader
loader = DataLoader(dataset=dataset,batch_size=2,shuffle=True,num_workers=2)

#load dummy model
model = SpliceDummy(hidden_dim=32)

#optimizer
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

#training with one batch
batch = next(iter(loader))

sequence = batch["sequence"]
labels = batch["labels"]
loss_mask = batch["loss_mask"]

logits = model(sequence)

loss = splice_loss(logits,labels,loss_mask)

print("loss: ",loss.item())

loss.backward()
optimizer.step()

