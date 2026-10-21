# Nucleotide Transformer Fine-tuning

This repository contains Python experiments for fine-tuning the Nucleotide Transformer model on genomic sequence classification tasks, with a focus on promoter detection and splice-site prediction.

## Overview

The project uses the Hugging Face `transformers` library and the `InstaDeepAI/nucleotide-transformer-500m-human-ref` checkpoint to adapt a pretrained DNA foundation model for binary classification on genomic sequences.

Key tasks included in the codebase:
- Promoter classification
- Splice-site classification
- Benchmarking and experimentation across fine-tuning strategies

## Repository structure

```text
.
├── .gitignore
├── requirements.txt
├── finetuning/
│   ├── promoter.txt
│   ├── promoter_all.py
│   ├── promoter_all_layers.py
│   ├── promoter_finetuning_1.py
│   ├── promoter_finetuning_IA3.py
│   ├── splice.txt
│   ├── splice_benchmark.py
│   ├── splice_classes.py
│   ├── splice_dataset.py
│   ├── splice_dummy.py
│   ├── splice_predicition_base.py
│   └── filetest.py
└── README.md
```

## Requirements

Python 3.10+ is recommended.

Install the project dependencies:

```bash
pip install -r requirements.txt
```

This includes PyTorch, Hugging Face `transformers`, `datasets`, `scikit-learn`, and related scientific Python tooling.

## Training and evaluation workflow

The scripts in `finetuning/` are designed to:
1. Load genomic sequence data from parquet files,
2. Tokenize DNA sequences for the Nucleotide Transformer,
3. Fine-tune a task-specific classification head,
4. Evaluate model quality with metrics such as Matthews correlation coefficient (MCC).

## Example usage

Promoter fine-tuning:

```bash
python finetuning/promoter_finetuning_1.py
```

Benchmark or evaluate splice-site models:

```bash
python finetuning/splice_benchmark.py
```

## Data assumptions

Several scripts expect datasets to be available in a structure similar to:

```text
data/
├── promoter_all/
│   ├── train.parquet
│   └── test.parquet
└── ...
```

If your local dataset is stored elsewhere, update the `data_files` paths in the script accordingly.

## Notes

- Models are loaded from Hugging Face via `AutoTokenizer` and `AutoModel`.
- The training code uses a lightweight classification head on top of the pretrained DNA transformer.
- `requirements.txt` appears to include a broad environment for ML and data-science work; install only what is needed for your setup if you want a lighter environment.

## License

This repository does not include an explicit license file. Please check the repository settings or contact the project owner for licensing details before using or redistributing the code.

## Acknowledgements

This project builds on the Nucleotide Transformer foundation model from InstaDeepAI and the Hugging Face ecosystem for transformer-based genomic modeling.
