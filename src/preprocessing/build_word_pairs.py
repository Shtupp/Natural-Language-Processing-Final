import json
import csv
import random
from pathlib import Path


def load_sentences(path, max_sentences=None):
    """Loads tokenized sentences as lists of words,
    optionally limiting to the first max_sentences sentences."""
    sentences = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if max_sentences and len(sentences) >= max_sentences:
                break
            tokens = line.strip().split()
            if tokens:
                sentences.append(tokens)
    return sentences


def load_vocab(path):
    """Loads vocabulary from JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return set(json.load(f).keys())


def generate_positive_pairs(en_sentences, es_sentences, en_vocab, es_vocab):
    """
    Generates positive word pairs from aligned sentence pairs.
    Every unique (en_word, es_word) co-occurrence across aligned
    sentences is treated as a positive alignment candidate.
    """
    positive_pairs = set()

    for en_tokens, es_tokens in zip(en_sentences, es_sentences):
        en_words = set(t for t in en_tokens if t in en_vocab)
        es_words = set(t for t in es_tokens if t in es_vocab)

        for en_word in en_words:
            for es_word in es_words:
                positive_pairs.add((en_word, es_word))

    return positive_pairs


def generate_negative_pairs(en_sentences, es_sentences, en_vocab, es_vocab,
                            positive_pairs, num_negatives, seed=42):
    """
    Generates negative word pairs by sampling words from
    non-aligned sentence pairs.
    """
    random.seed(seed)
    negative_pairs = set()
    n = len(en_sentences)

    en_word_pool = [
        list(set(t for t in sent if t in en_vocab))
        for sent in en_sentences
    ]
    es_word_pool = [
        list(set(t for t in sent if t in es_vocab))
        for sent in es_sentences
    ]

    attempts = 0
    max_attempts = num_negatives * 10

    while len(negative_pairs) < num_negatives and attempts < max_attempts:
        i = random.randint(0, n - 1)
        j = random.randint(0, n - 1)

        if i == j:
            attempts += 1
            continue

        if not en_word_pool[i] or not es_word_pool[j]:
            attempts += 1
            continue

        en_word = random.choice(en_word_pool[i])
        es_word = random.choice(es_word_pool[j])
        pair = (en_word, es_word)

        if pair not in positive_pairs:
            negative_pairs.add(pair)

        attempts += 1

    return negative_pairs


def save_word_pairs(positive_pairs, negative_pairs, output_path):
    """Saves word pairs to a CSV with columns: en_word, es_word, label."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_pairs = (
        [(en, es, 1) for en, es in positive_pairs] +
        [(en, es, 0) for en, es in negative_pairs]
    )

    random.shuffle(all_pairs)

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['en_word', 'es_word', 'label'])
        writer.writerows(all_pairs)

    print(f"Saved {len(positive_pairs)} positive and "
          f"{len(negative_pairs)} negative pairs -> {output_path}")


def build_word_pairs(config, max_sentences=None):
    if max_sentences:
        print(f"Limiting to first {max_sentences} sentences.")

    print("Loading sentences...")
    en_sentences = load_sentences(
        config['data']['tokenized_en'],
        max_sentences=max_sentences
    )
    es_sentences = load_sentences(
        config['data']['tokenized_es'],
        max_sentences=max_sentences
    )

    print("Loading vocabularies...")
    en_vocab = load_vocab(config['data']['vocab_en'])
    es_vocab = load_vocab(config['data']['vocab_es'])

    print("Generating positive pairs...")
    positive_pairs = generate_positive_pairs(
        en_sentences, es_sentences, en_vocab, es_vocab
    )
    print(f"Found {len(positive_pairs)} positive pairs.")

    num_negatives = int(len(positive_pairs) * config['preprocessing']['negative_ratio'])
    print(f"Generating {num_negatives} negative pairs...")
    negative_pairs = generate_negative_pairs(
        en_sentences, es_sentences, en_vocab, es_vocab,
        positive_pairs, num_negatives
    )

    save_word_pairs(positive_pairs, negative_pairs, config['data']['word_pairs'])


if __name__ == '__main__':
    import argparse
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--max_sentences',
        type=int,
        default=None,
        help='Maximum number of sentences to use when building word pairs'
    )
    args = parser.parse_args()

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    build_word_pairs(config, max_sentences=args.max_sentences)
