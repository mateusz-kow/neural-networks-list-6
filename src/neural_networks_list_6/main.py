import math
import random
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F
from names_dataset import NameDataset
from torch.utils.data import DataLoader, Dataset

PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

CHARS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + [chr(i) for i in range(ord("a"), ord("z") + 1)]
STOI = {ch: i for i, ch in enumerate(CHARS)}
ITOS = dict(enumerate(CHARS))

PAD_IDX = STOI[PAD_TOKEN]
SOS_IDX = STOI[SOS_TOKEN]
EOS_IDX = STOI[EOS_TOKEN]
VOCAB_SIZE = len(CHARS)
MAX_LEN = 16


def normalize_name(name: str) -> str | None:
    """Zamienia znaki diakrytyczne na ASCII i filtruje imiona spoza a-z."""
    if not name:
        return None
    nfkd = unicodedata.normalize("NFKD", name.lower().strip())
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))

    if not ascii_name.isalpha() or not all("a" <= c <= "z" for c in ascii_name):
        return None
    if len(ascii_name) > MAX_LEN - 1:
        return None
    return ascii_name


def load_names(countries: tuple[str, ...] = ("PL",), top_n: int = 15000) -> list[str]:
    """Pobiera i czyści imiona z names-dataset dla wybranych krajów."""
    nd = NameDataset()
    raw_names: set[str] = set()

    for country in countries:
        top = nd.get_top_names(n=top_n, country_alpha2=country)
        if isinstance(top, dict) and country in top:
            country_data = top[country]
            if isinstance(country_data, dict):
                for gender in ("M", "F"):
                    raw_names.update(country_data.get(gender, []))

    cleaned = {norm for n in raw_names if (norm := normalize_name(n)) is not None}
    return sorted(cleaned)


class NamesDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, names: list[str], max_len: int = MAX_LEN) -> None:
        self.names = names
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.names[idx]
        x_tokens = [SOS_IDX] + [STOI[c] for c in name]
        y_tokens = [STOI[c] for c in name] + [EOS_IDX]

        pad_len = self.max_len - len(x_tokens)
        x_tokens += [PAD_IDX] * pad_len
        y_tokens += [PAD_IDX] * pad_len

        return torch.tensor(x_tokens, dtype=torch.long), torch.tensor(y_tokens, dtype=torch.long)


class CausalSelfAttention(nn.Module):
    causal_mask: torch.Tensor

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        mask = torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = x.shape

        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model)
        scores = scores + self.causal_mask[:seq_len, :seq_len]

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = attn_weights @ v
        return self.w_o(out)


class AttentionBlock(nn.Module):
    """Pojedyncza warstwa Self-Attention z normalizacją i połączeniem rezydualnym."""

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1, use_residual: bool = True) -> None:
        super().__init__()
        self.use_residual = use_residual
        self.ln = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, max_len, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.attn(self.ln(x))
        return x + out if self.use_residual else out


class NameTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 32,
        num_layers: int = 3,
        max_len: int = MAX_LEN,
        use_pos_emb: bool = True,
        use_residual: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.use_pos_emb = use_pos_emb

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        if use_pos_emb:
            self.pos_emb = nn.Embedding(max_len, d_model)

        self.layers = nn.ModuleList(
            [AttentionBlock(d_model, max_len, dropout, use_residual) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        x = self.token_emb(idx)

        if self.use_pos_emb:
            positions = torch.arange(0, seq_len, device=idx.device).unsqueeze(0)
            x = x + self.pos_emb(positions)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_f(x)
        return self.head(x)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / max(total_batches, 1)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


@torch.no_grad()
def generate_name(
    model: nn.Module,
    device: torch.device,
    prefix: str = "",
    temperature: float = 0.8,
) -> str:
    """Generuje imię znak po znaku aż do napotkania tokena <EOS>."""
    model.eval()
    tokens = [SOS_IDX] + [STOI[c] for c in prefix.lower() if c in STOI]
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(MAX_LEN - len(tokens)):
        logits = model(idx)
        next_token_logits = logits[:, -1, :] / temperature
        next_token_logits[:, PAD_IDX] = float("-inf")
        next_token_logits[:, SOS_IDX] = float("-inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        if next_token.item() == EOS_IDX:
            break

        idx = torch.cat([idx, next_token], dim=1)

    generated_chars = [ITOS[i] for i in idx[0].tolist()[1:]]
    return "".join(generated_chars).capitalize()


def main() -> None:
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")

    all_names = load_names(countries=("PL",), top_n=15000)
    random.shuffle(all_names)
    print(f"Załadowano {len(all_names)} unikalnych imion.")

    split_idx = int(0.9 * len(all_names))
    train_ds = NamesDataset(all_names[:split_idx])
    test_ds = NamesDataset(all_names[split_idx:])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = NameTransformer(
        d_model=32,
        num_layers=3,
        max_len=MAX_LEN,
        use_pos_emb=True,
        use_residual=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    for epoch in range(1, 16):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        val_loss, val_ppl = evaluate(model, test_loader, criterion, device)
        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss / len(train_loader):.4f} | "
            f"Test Loss: {val_loss:.4f} | "
            f"Test PPL: {val_ppl:.2f}"
        )

    print("\nWygenerowane imiona (od zera):")
    print([generate_name(model, device) for _ in range(10)])

    print("\nUzupełnianie prefiksu 'Ma':")
    print([generate_name(model, device, prefix="ma") for _ in range(10)])
