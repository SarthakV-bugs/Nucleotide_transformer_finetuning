#inputs -> hg38.fa, hg38.fa.fai, annotations.gtf
#load genome (indexed)
# parse GTF → splice site sets
# define train/test chromosomes
# for each splice site:
#     extract 6kb window
#     generate dense labels
#     apply loss mask
#     save sample
# generated positive samples with each window consisting of atleast one splice site(donor or acceptor)
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from pyfaidx import Fasta
import numpy as np

os.makedirs("../splice_dataset/positives", exist_ok=True)#out dir to save the generated samples
os.makedirs("../splice_dataset/negatives", exist_ok=True)


#CONFIGS
WINDOW_SIZE = 6000
HALF_WINDOW_SIZE = int(WINDOW_SIZE/2)

#label vectors
LABEL_NONE = 0
LABEL_ACCEPTOR= 1
LABEL_DONOR = 2

#loss
LOSS_START = 500 #central 5000 bp
LOSS_END = 5500

#load the reference genome
def load_genome():
    genome = Fasta("/home/ibab/Desktop/Sem4/human_hg38/1_reference/hg38.fa",
                   as_raw=True, #raw_string
                    sequence_always_upper=True
    )

    #checks for the genome loaded
    print(list(genome.keys())[:5])
    print(len(genome["chr1"]))
    print(genome["chr1"][100000:100010]) #10 bases of the chr1 genome

    return genome

#parse the GTF file to extract the splice sites
# Site	Genomic position
# Acceptor	exon start
# Donor	exon end

#build look up sets
def parse_gtf(gtf_path):
    acceptor_sites = set() #(chrom, position, strand)
    donor_sites = set()

    with open(gtf_path, "r") as gtf:
        for line in gtf:
            #skip the comments in the gtf file
            if line.startswith("#"):
                continue

            fields = line.strip().split("\t")
            if len(fields) < 9:
                continue

            chrom = fields[0]
            feature = fields[2]
            start = int(fields[3]) #1 based indexing in GTF Files, convert it to 0 based python
            end = int(fields[4])
            strand = fields[6]

            #exon check
            if feature != "exon":
                continue

            #convert to 0 based genomic positions(python), important concept in genomics
            exon_start = start - 1
            exon_end = end - 1

            #store splice sites
            acceptor_sites.add((chrom, exon_start, strand))
            donor_sites.add((chrom, exon_end, strand))

    return acceptor_sites, donor_sites

#define reverse complement function, A->T, C->G
def reverse_complement(sequence):
    """Reverse complement a nucleotide sequence."""
    #first make a translation table using maketrans
    #apply the translation method on the seq
    #reverse the string by slicing
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]

#generate labels for 6000-bp window
def generate_windows(genome, donor_sites, acceptor_sites):

    MAX_SAMPLES = 1000
    sample_id = 0
    for site in donor_sites:
        if sample_id >= MAX_SAMPLES:
            break

        chrom = site[0]
        center_pos = site[1]
        strand = site[2]

        window_start = center_pos - HALF_WINDOW_SIZE
        window_end = center_pos + HALF_WINDOW_SIZE

        if window_start < 0 or window_end > len(genome[chrom]):
            continue

        sequence = genome[chrom][window_start:window_end]

        if len(sequence) != WINDOW_SIZE:
            continue

        if "N" in sequence:
            continue

        if strand == "-": #perform reverse complement
            sequence = reverse_complement(sequence)

        # print(chrom,center_pos,strand)
        # print(sequence[:10],"...", sequence[-10:])
        # print(len(sequence))

        # labels     # length 6000, values: 0 / 1 / 2
        # loss_mask  # length 6000, central 5000 = 1
        labels = np.zeros(WINDOW_SIZE, dtype=np.int8)

        for i in range(WINDOW_SIZE):

            genomic_pos = window_start + i

            if (chrom, genomic_pos, strand) in acceptor_sites:
                labels[i] = LABEL_ACCEPTOR

            elif (chrom, genomic_pos, strand) in donor_sites:
                labels[i] = LABEL_DONOR

        #loss mask
        loss_mask = np.zeros(WINDOW_SIZE, dtype=np.int8)
        loss_mask[LOSS_START:LOSS_END] = 1
        #
        # print(chrom, center_pos, strand)
        # print(sequence[:10], "...", sequence[-10:])
        # print("Length:", len(sequence))
        # print("Acceptors:", np.sum(labels == LABEL_ACCEPTOR))
        # print("Donors:", np.sum(labels == LABEL_DONOR))
        # print("Non-zero labels at:", np.where(labels != 0)[0][:10])
        # print("-" * 50)
        #
        # # stop after one example for now
        # break
        out_path = f"splice_dataset/positives/sample_{sample_id}.npz"

        np.savez_compressed(
            out_path,
            sequence=sequence,
            labels=labels,
            loss_mask=loss_mask,
            chrom=chrom,
            center_pos=center_pos,
            strand=strand
        )

        sample_id += 1
        if sample_id % 100 == 0:
            print(f"Generated {sample_id} samples")


import random
#generate negative samples, rejection sampling algorithm, control group
def generate_negative_windows(genome, acceptor_sites, donor_sites):

    MAX_NEGATIVES = 1000
    negative_id = 0

    chromosomes = list(genome.keys())

    while negative_id < MAX_NEGATIVES:

        chrom = random.choice(chromosomes)
        chrom_len = len(genome[chrom])

        #skip short contigs, contigs lesser in size than window size
        if chrom_len < WINDOW_SIZE:
            continue
        # choose a random center with full window available
        center_pos = random.randint(
            HALF_WINDOW_SIZE,
            chrom_len - HALF_WINDOW_SIZE - 1
        )

        window_start = center_pos - HALF_WINDOW_SIZE
        window_end = center_pos + HALF_WINDOW_SIZE

        sequence = genome[chrom][window_start:window_end]

        if len(sequence) != WINDOW_SIZE:
            continue

        if "N" in sequence:
            continue

        # check if any splice site exists in the window (both strands)
        is_clean = True

        for i in range(WINDOW_SIZE):
            genomic_pos = window_start + i

            if ((chrom, genomic_pos, "+") in acceptor_sites or
                (chrom, genomic_pos, "+") in donor_sites or
                (chrom, genomic_pos, "-") in acceptor_sites or
                (chrom, genomic_pos, "-") in donor_sites):
                is_clean = False
                break

        if not is_clean:
            continue

        # labels are zero in negative samples
        labels = np.zeros(WINDOW_SIZE, dtype=np.int8)

        loss_mask = np.zeros(WINDOW_SIZE, dtype=np.int8)
        loss_mask[LOSS_START:LOSS_END] = 1 #loss mask is assigned for loss func

        out_path = f"splice_dataset/negatives/sample_{negative_id}.npz"

        np.savez_compressed(
            out_path,
            sequence=sequence,
            labels=labels,
            loss_mask=loss_mask,
            chrom=chrom,
            center_pos=center_pos,
            strand="."
        )

        negative_id += 1

        if negative_id % 100 == 0:
            print(f"Generated {negative_id} negative samples")

def main():
    genome = load_genome()

    gtf_path = "/home/ibab/Desktop/Sem4/human_hg38/gencode.v44.annotation.gtf"
    acceptor_sites, donor_sites = parse_gtf(gtf_path)

    # generate_windows(genome, donor_sites, acceptor_sites) #positives
    generate_negative_windows(genome, acceptor_sites, donor_sites)  # negatives

if __name__ == '__main__':
    main()
