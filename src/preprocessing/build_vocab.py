from pathlib import Path
from collections import Counter
import json

def build_vocab(tokenized_path, vocab_path, min_freq=2):
    tokenized_path = Path(tokenized_path)
    vocab_path = Path(vocab_path)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()

    with open(tokenized_path, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = line.strip().split()
            counts.update(tokens)

    # Filter by minimum frequency and sort by frequency descending
    vocab = {
        word: {
            'count': count,
            'index': idx
        }
        for idx, (word, count) in enumerate(counts.most_common())
        if count >= min_freq
    }

    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print(f"Built vocabulary of {len(vocab)} words -> {vocab_path}")
    return vocab

def build_vocabs(config):
    build_vocab(
        config['data']['tokenized_en'],
        config['data']['vocab_en'],
        min_freq=config['preprocessing']['min_freq']
    )
    build_vocab(
        config['data']['tokenized_es'],
        config['data']['vocab_es'],
        min_freq=config['preprocessing']['min_freq']
    )

if __name__ == '__main__':
    import yaml
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    build_vocabs(config)
