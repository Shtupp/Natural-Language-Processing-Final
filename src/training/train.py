import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import json
import yaml
from pathlib import Path

from src.model.alignment_model import AlignmentModel
from src.training.loss import alignment_loss


class WordPairDataset(Dataset):
    """
    PyTorch Dataset for word pair alignment training.
    Loads embeddings and word pairs, returns embedding vectors
    and labels for each pair.
    """
    def __init__(self, word_pairs_path, embeddings_en_path, embeddings_es_path):
        print("Loading word pairs...")
        self.pairs = pd.read_csv(word_pairs_path)

        print("Loading embeddings...")
        with open(embeddings_en_path, 'r', encoding='utf-8') as f:
            self.embeddings_en = json.load(f)
        with open(embeddings_es_path, 'r', encoding='utf-8') as f:
            self.embeddings_es = json.load(f)

        # Filter out pairs where either word has no embedding
        before = len(self.pairs)
        self.pairs = self.pairs[
            self.pairs['en_word'].isin(self.embeddings_en) &
            self.pairs['es_word'].isin(self.embeddings_es)
        ].reset_index(drop=True)
        after = len(self.pairs)

        if before - after > 0:
            print(f"Filtered {before - after} pairs missing embeddings.")
        print(f"Dataset ready: {after} pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]
        src_embed = torch.tensor(
            self.embeddings_en[row['en_word']], dtype=torch.float32
        )
        tgt_embed = torch.tensor(
            self.embeddings_es[row['es_word']], dtype=torch.float32
        )
        label = torch.tensor([row['label']], dtype=torch.float32)
        return src_embed, tgt_embed, label


def evaluate(model, dataloader, device):
    """
    Evaluates model on a dataloader, returning average loss
    and accuracy.
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for src_embed, tgt_embed, labels in dataloader:
            src_embed = src_embed.to(device)
            tgt_embed = tgt_embed.to(device)
            labels = labels.to(device)

            predictions = model(src_embed, tgt_embed)
            loss = alignment_loss(predictions, labels)
            total_loss += loss.item()

            predicted = (predictions >= 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def save_checkpoint(model, optimizer, epoch, loss, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"checkpoint_epoch_{epoch}.pt"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, checkpoint_path)
    print(f"Checkpoint saved -> {checkpoint_path}")


def train(config):
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")

    # Dataset
    dataset = WordPairDataset(
        config['data']['word_pairs'],
        config['data']['embeddings_en'],
        config['data']['embeddings_es']
    )

    # Split into train and validation sets (90/10)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['model']['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['model']['batch_size'],
        shuffle=False
    )

    # Model, optimizer
    model = AlignmentModel(
        embedding_dim=config['model']['embedding_dim'],
        hidden_dim=config['model']['hidden_dim']
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config['model']['learning_rate']
    )

    # Training loop
    num_epochs = config['model']['num_epochs']
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0

        for batch_idx, (src_embed, tgt_embed, labels) in enumerate(train_loader):
            src_embed = src_embed.to(device)
            tgt_embed = tgt_embed.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            predictions = model(src_embed, tgt_embed)
            loss = alignment_loss(predictions, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}/{num_epochs} "
                      f"Batch {batch_idx}/{len(train_loader)} "
                      f"Loss: {loss.item():.4f}")

        avg_train_loss = total_loss / len(train_loader)
        val_loss, val_accuracy = evaluate(model, val_loader, device)

        print(f"Epoch {epoch}/{num_epochs} complete | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Accuracy: {val_accuracy:.4f}")

        save_checkpoint(
            model, optimizer, epoch, avg_train_loss,
            config['model']['output_dir']
        )

    print("Training complete.")


if __name__ == '__main__':
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    train(config)
