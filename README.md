# Neural Word Alignment Model

A neural word alignment model trained on a parallel English/Spanish corpus. 
Given a pair of words, the model outputs a probability that the two words 
are translations of one another.

## Overview

The pipeline consists of three stages:

1. **Embedding generation** — trains fastText embeddings on a tokenized corpus
2. **Word pair construction** — generates positive and negative alignment pairs for training
3. **Model training** — trains a neural scoring model on the word pairs

NOTE: The corpus and embeddings have been excluded from this repository for the sake of file size. Before running any of these programs, download the parallel Spanish-English corpus from the Europarl Parallel Corpus site, rename the corpus files to tokenized.en and tokenized.es respectively, and place them in /data/processed/.

## Requirements

To run these programs on my system I had to install dependencies inside a virtual environment, which you might have to as well:


```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download es_core_news_sm
```

## Usage

### 1. Build vocabularies

```bash
python -m src.preprocessing.build_vocab
```

### 2. Generate embeddings

The `--max_sentences` flag limits how many sentences are used for training. 
Recommended on machines with limited memory:

```bash
python -m src.embeddings.embed --max_sentences 10000
```

### 3. Build word pair dataset

Use the same `--max_sentences` value as embedding generation for consistency:

```bash
python -m src.preprocessing.build_word_pairs --max_sentences 10000
```

### 4. Train the model

```bash
python -m src.training.train
```

Training progress is printed to the terminal each epoch. Checkpoints are 
saved to `checkpoints/` after every epoch.

### 5. Run inference

Launch the interactive inference session using the most recent checkpoint:

```bash
python -m src.training.inference
```

Or specify a particular checkpoint:

```bash
python -m src.training.inference --checkpoint checkpoints/checkpoint_epoch_5.pt
```

#### Inference commands

| Command | Description |
|---|---|
| `pair <en_word> <es_word>` | Probability that two words are translations |
| `top <en_word>` | Top 10 Spanish translation candidates for an English word |
| `quit` | Exit the inference session |


## Model Architecture

The alignment model takes fastText embedding vectors for an English and 
Spanish word as input. Each embedding is projected into a shared scoring 
space via separate linear layers, combined additively with a tanh activation, 
then passed through batch normalization, dropout, and a final linear layer 
to produce an alignment probability via sigmoid activation.
