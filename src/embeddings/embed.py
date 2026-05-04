from pathlib import Path
from gensim.models import FastText
import json
import yaml


class SentenceStream:
    """
    Streams sentences from a tokenized file one at a time
    rather than loading the entire file into memory.
    Optionally limits to the first max_sentences sentences.
    """
    def __init__(self, path, max_sentences=None):
        self.path = path
        self.max_sentences = max_sentences

    def __iter__(self):
        count = 0
        with open(self.path, 'r', encoding='utf-8') as f:
            for line in f:
                if self.max_sentences and count >= self.max_sentences:
                    break
                tokens = line.strip().split()
                if tokens:
                    yield tokens
                    count += 1


def train_fasttext(sentences, embedding_dim, min_count):
    """Trains a FastText model on the provided sentences."""
    model = FastText(
        sentences=sentences,
        vector_size=embedding_dim,
        window=5,
        min_count=min_count,
        workers=4,
        epochs=10
    )
    return model


def save_embeddings(model, vocab_path, output_path):
    """
    Saves embeddings for vocab words only rather than the full
    fastText model, keeping output size manageable.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    embeddings = {}
    skipped = 0
    for word in vocab:
        if word in model.wv:
            embeddings[word] = model.wv[word].tolist()
        else:
            skipped += 1

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(embeddings, f, ensure_ascii=False)

    print(f"Saved {len(embeddings)} embeddings -> {output_path}")
    if skipped > 0:
        print(f"Skipped {skipped} vocab words not found in model")


def generate_embeddings(config, max_sentences=None):
    embedding_dim = config['model']['embedding_dim']
    min_freq = config['preprocessing']['min_freq']

    if max_sentences:
        print(f"Limiting to first {max_sentences} sentences per language.")

    for lang, tokenized_path, vocab_path, output_path in [
        (
            'en',
            config['data']['tokenized_en'],
            config['data']['vocab_en'],
            config['data']['embeddings_en']
        ),
        (
            'es',
            config['data']['tokenized_es'],
            config['data']['vocab_es'],
            config['data']['embeddings_es']
        )
    ]:
        print(f"Training fastText embeddings for {lang}...")
        sentences = SentenceStream(tokenized_path, max_sentences=max_sentences)
        model = train_fasttext(sentences, embedding_dim, min_freq)
        save_embeddings(model, vocab_path, output_path)
        print(f"Done with {lang}.")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--max_sentences',
        type=int,
        default=None,
        help='Maximum number of sentences to use for training embeddings'
    )
    args = parser.parse_args()

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    generate_embeddings(config, max_sentences=args.max_sentences)
