import torch
import json
import yaml
from pathlib import Path

from src.model.alignment_model import AlignmentModel


def load_model(checkpoint_path, config, device):
    """Loads a trained model from a checkpoint file."""
    model = AlignmentModel(
        embedding_dim=config['model']['embedding_dim'],
        hidden_dim=config['model']['hidden_dim']
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded model from {checkpoint_path} "
          f"(epoch {checkpoint['epoch']}, "
          f"loss {checkpoint['loss']:.4f})")
    return model


def load_embeddings(embeddings_en_path, embeddings_es_path):
    """Loads English and Spanish embedding dictionaries."""
    print("Loading embeddings...")
    with open(embeddings_en_path, 'r', encoding='utf-8') as f:
        embeddings_en = json.load(f)
    with open(embeddings_es_path, 'r', encoding='utf-8') as f:
        embeddings_es = json.load(f)
    print(f"Loaded {len(embeddings_en)} English and "
          f"{len(embeddings_es)} Spanish embeddings.")
    return embeddings_en, embeddings_es


def get_alignment_probability(model, en_word, es_word,
                               embeddings_en, embeddings_es, device):
    """
    Returns the alignment probability P(es_word | en_word)
    for a single word pair.
    """
    if en_word not in embeddings_en:
        print(f"'{en_word}' not found in English embeddings.")
        return None
    if es_word not in embeddings_es:
        print(f"'{es_word}' not found in Spanish embeddings.")
        return None

    src_embed = torch.tensor(
        embeddings_en[en_word], dtype=torch.float32
    ).unsqueeze(0).to(device)

    tgt_embed = torch.tensor(
        embeddings_es[es_word], dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = model(src_embed, tgt_embed)

    return prob.item()


def get_top_translations(model, en_word, embeddings_en, embeddings_es,
                          device, top_n=10):
    """
    Given an English word, scores it against every word in the
    Spanish vocabulary and returns the top_n most probable translations.
    """
    if en_word not in embeddings_en:
        print(f"'{en_word}' not found in English embeddings.")
        return None

    src_embed = torch.tensor(
        embeddings_en[en_word], dtype=torch.float32
    ).unsqueeze(0).to(device)

    results = []

    for es_word, es_vector in embeddings_es.items():
        tgt_embed = torch.tensor(
            es_vector, dtype=torch.float32
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            prob = model(src_embed, tgt_embed).item()

        results.append((es_word, prob))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]


def find_best_checkpoint(output_dir):
    """
    Returns the path of the most recently saved checkpoint,
    i.e. the one with the highest epoch number.
    """
    output_dir = Path(output_dir)
    checkpoints = list(output_dir.glob("checkpoint_epoch_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {output_dir}")
    # Sort by epoch number extracted from filename
    checkpoints.sort(key=lambda p: int(p.stem.split('_')[-1]))
    return checkpoints[-1]


def run_inference(config, checkpoint_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Use provided checkpoint or fall back to most recent
    if checkpoint_path is None:
        checkpoint_path = find_best_checkpoint(config['model']['output_dir'])
        print(f"No checkpoint specified, using most recent: {checkpoint_path}")

    model = load_model(checkpoint_path, config, device)
    embeddings_en, embeddings_es = load_embeddings(
        config['data']['embeddings_en'],
        config['data']['embeddings_es']
    )

    print("\nNeural Alignment Model — Interactive Inference")
    print("Commands:")
    print("  pair <en_word> <es_word>  — probability for a specific pair")
    print("  top <en_word>             — top 10 Spanish translations")
    print("  quit                      — exit\n")

    while True:
        try:
            user_input = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        parts = user_input.split()

        if parts[0] == 'quit':
            print("Exiting.")
            break

        elif parts[0] == 'pair' and len(parts) == 3:
            en_word, es_word = parts[1], parts[2]
            prob = get_alignment_probability(
                model, en_word, es_word,
                embeddings_en, embeddings_es, device
            )
            if prob is not None:
                print(f"P({es_word} | {en_word}) = {prob:.4f}")

        elif parts[0] == 'top' and len(parts) == 2:
            en_word = parts[1]
            print(f"Top translations for '{en_word}':")
            results = get_top_translations(
                model, en_word, embeddings_en, embeddings_es, device
            )
            if results:
                for rank, (es_word, prob) in enumerate(results, 1):
                    print(f"  {rank:>2}. {es_word:<20} {prob:.4f}")

        else:
            print("Unrecognised command. "
                  "Use 'pair <en> <es>', 'top <en>', or 'quit'.")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to a specific checkpoint file. '
             'Defaults to most recent checkpoint in output_dir.'
    )
    args = parser.parse_args()

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    run_inference(config, checkpoint_path=args.checkpoint)
