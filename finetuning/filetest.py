from Finetuning_NT.splice_classes import SpliceDataset
from collections import Counter

dataset = SpliceDataset(
    "/splice_dataset/"
)

print("Total samples:", len(dataset))

chrom_counts = Counter()
for i in range(len(dataset)):
    sample = dataset[i]
    chrom_counts[sample["chrom"]] += 1

for chrom, count in chrom_counts.most_common():
    print(chrom, count)
