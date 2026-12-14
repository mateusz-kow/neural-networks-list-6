import copy
import math
import random
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F
from names_dataset import NameDataset
from torch.utils.data import DataLoader, Dataset

# ==========================================
# 1. STAŁE I SŁOWNIK ZNAKÓW
# ==========================================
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


# ==========================================
# 2. PRZYGOTOWANIE DANYCH (Z PODZIAŁEM M / F)
# ==========================================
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


def load_names_by_gender(
    countries: tuple[str, ...] = ("PL",), top_n: int = 15000
) -> tuple[list[str], list[str], list[str]]:
    """Pobiera imiona z podziałem na żeńskie (F), męskie (M) oraz wszystkie unikalne."""
    nd = NameDataset()
    female_raw: set[str] = set()
    male_raw: set[str] = set()

    for country in countries:
        top = nd.get_top_names(n=top_n, country_alpha2=country)
        if isinstance(top, dict) and country in top:
            country_data = top[country]
            if isinstance(country_data, dict):
                female_raw.update(country_data.get("F", []))
                male_raw.update(country_data.get("M", []))

    female_clean = sorted({norm for n in female_raw if (norm := normalize_name(n)) is not None})
    male_clean = sorted({norm for n in male_raw if (norm := normalize_name(n)) is not None})

    # Usuwamy imiona uniseksowe z czystych zbiorów preferencji, żeby sygnał był wyraźny
    f_set, m_set = set(female_clean), set(male_clean)
    female_only = sorted(f_set - m_set)
    male_only = sorted(m_set - f_set)
    all_names = sorted(f_set | m_set)

    return all_names, female_only, male_only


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


class PreferenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Zbiór par (chosen, rejected) dla treningu DPO."""

    def __init__(self, pairs: list[tuple[str, str]], max_len: int = MAX_LEN) -> None:
        self.pairs = pairs
        self.max_len = max_len

    def _encode(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        x_tokens = [SOS_IDX] + [STOI[c] for c in name]
        y_tokens = [STOI[c] for c in name] + [EOS_IDX]

        pad_len = self.max_len - len(x_tokens)
        x_tokens += [PAD_IDX] * pad_len
        y_tokens += [PAD_IDX] * pad_len

        return torch.tensor(x_tokens, dtype=torch.long), torch.tensor(y_tokens, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        chosen_name, rejected_name = self.pairs[idx]
        c_x, c_y = self._encode(chosen_name)
        r_x, r_y = self._encode(rejected_name)
        return c_x, c_y, r_x, r_y


def build_simulated_pairs(
    preferred_pool: list[str],
    rejected_pool: list[str],
    pref_prob: float,
    num_pairs: int = 3000,
) -> list[tuple[str, str]]:
    """Tworzy pary (chosen, rejected), gdzie preferowana kategoria wygrywa z zadanym prawdopodobieństwem."""
    pairs: list[tuple[str, str]] = []
    for _ in range(num_pairs):
        pref = random.choice(preferred_pool)
        rej = random.choice(rejected_pool)
        if random.random() < pref_prob:
            pairs.append((pref, rej))
        else:
            pairs.append((rej, pref))
    return pairs


# ==========================================
# 3. ARCHITEKTURA TRANSFORMERA (CZĘŚĆ 1)
# ==========================================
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


# ==========================================
# 4. EWALUACJA, GENERACJA (TEMP + TOP-K) ORAZ DPO
# ==========================================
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
    perplexity = math.exp(min(avg_loss, 20.0))  # zabezpieczenie przed overflow
    return avg_loss, perplexity


@torch.no_grad()
def generate_name(
    model: nn.Module,
    device: torch.device,
    prefix: str = "",
    temperature: float = 0.8,
    top_k: int | None = None,
) -> str:
    """Generuje imię znak po znaku z obsługą temperatury oraz filtrowania top-k."""
    model.eval()
    tokens = [SOS_IDX] + [STOI[c] for c in prefix.lower() if c in STOI]
    tokens = tokens[: MAX_LEN - 1]
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(MAX_LEN - len(tokens)):
        logits = model(idx)
        next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

        # Blokujemy generację PAD oraz ponownego SOS
        next_token_logits[:, PAD_IDX] = float("-inf")
        next_token_logits[:, SOS_IDX] = float("-inf")

        # Filtrowanie top-k: zerujemy prawdopodobieństwa (ustawiając -inf) poza k najlepszymi
        if top_k is not None and top_k > 0:
            k = min(top_k, next_token_logits.size(-1))
            top_values, _ = torch.topk(next_token_logits, k)
            min_top_value = top_values[:, [-1]]
            next_token_logits[next_token_logits < min_top_value] = float("-inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        if next_token.item() == EOS_IDX:
            break

        idx = torch.cat([idx, next_token], dim=1)

    generated_chars = [ITOS[i] for i in idx[0].tolist()[1:]]
    return "".join(generated_chars).capitalize()


def get_sequence_logps(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Oblicza sumę log-prawdopodobieństw tokenów sekwencji (ignorując PAD)."""
    logits = model(x)
    log_probs = F.log_softmax(logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=y.unsqueeze(-1)).squeeze(-1)
    valid_mask = (y != PAD_IDX).float()
    return (per_token_logps * valid_mask).sum(dim=-1)


def compute_dpo_loss(
    policy_model: nn.Module,
    ref_model: nn.Module,
    chosen_x: torch.Tensor,
    chosen_y: torch.Tensor,
    rejected_x: torch.Tensor,
    rejected_y: torch.Tensor,
    beta: float = 0.2,
) -> torch.Tensor:
    """Direct Preference Optimization (DPO) loss."""
    policy_chosen_logps = get_sequence_logps(policy_model, chosen_x, chosen_y)
    policy_rejected_logps = get_sequence_logps(policy_model, rejected_x, rejected_y)

    with torch.no_grad():
        ref_chosen_logps = get_sequence_logps(ref_model, chosen_x, chosen_y)
        ref_rejected_logps = get_sequence_logps(ref_model, rejected_x, rejected_y)

    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios

    return -F.logsigmoid(beta * logits).mean()


def train_dpo(
    base_model: nn.Module,
    pref_loader: DataLoader,
    eval_loaders: dict[str, DataLoader],
    criterion: nn.Module,
    device: torch.device,
    epochs: int = 8,
    lr: float = 5e-4,
    beta: float = 0.2,
) -> nn.Module:
    """Doucza kopię modelu bazowego metodą DPO i raportuje CE Loss oraz PPL dla podzbiorów."""
    policy_model = copy.deepcopy(base_model).to(device)
    ref_model = copy.deepcopy(base_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        policy_model.train()
        total_dpo_loss = 0.0

        for c_x, c_y, r_x, r_y in pref_loader:
            c_x, c_y = c_x.to(device), c_y.to(device)
            r_x, r_y = r_x.to(device), r_y.to(device)

            optimizer.zero_grad()
            loss = compute_dpo_loss(policy_model, ref_model, c_x, c_y, r_x, r_y, beta=beta)
            loss.backward()
            optimizer.step()
            total_dpo_loss += loss.item()

        # Ewaluacja CE Loss i Perplexity na wszystkich podzbiorach testowych
        metrics_str = []
        for split_name, loader in eval_loaders.items():
            ce_loss, ppl = evaluate(policy_model, loader, criterion, device)
            metrics_str.append(f"{split_name}: CE={ce_loss:.3f} (PPL={ppl:.2f})")

        print(
            f"  [DPO Epoch {epoch:02d}] DPO Loss: {total_dpo_loss / len(pref_loader):.4f} | " + " | ".join(metrics_str)
        )

    return policy_model


# ==========================================
# 5. GŁÓWNA PĘTLA EKSPERYMENTÓW (CZ. 1 + CZ. 2)
# ==========================================
def main() -> None:
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}\n")

    # ------------------------------------------
    # CZĘŚĆ 1: TRENING MODELU BAZOWEGO
    # ------------------------------------------
    print("=" * 60)
    print("CZĘŚĆ 1: TRENING MODELU BAZOWEGO (SFT / NEXT-TOKEN PREDICTION)")
    print("=" * 60)

    all_names, female_names, male_names = load_names_by_gender(countries=("PL", "US", "GB"), top_n=15000)
    random.shuffle(all_names)
    random.shuffle(female_names)
    random.shuffle(male_names)

    print(f"Załadowano {len(all_names)} imion (żeńskich: {len(female_names)}, męskich: {len(male_names)}).")

    split_idx = int(0.9 * len(all_names))
    train_ds = NamesDataset(all_names[:split_idx])
    test_ds = NamesDataset(all_names[split_idx:])

    # Wydzielamy osobne zbiory testowe dla kategorii preferowanej (F) i niechcianej (M)
    f_test_ds = NamesDataset(female_names[-300:])
    m_test_ds = NamesDataset(male_names[-300:])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    eval_loaders = {
        "All": DataLoader(test_ds, batch_size=64),
        "Pref(F)": DataLoader(f_test_ds, batch_size=64),
        "Rej(M)": DataLoader(m_test_ds, batch_size=64),
    }

    base_model = NameTransformer(
        d_model=32,
        num_layers=3,
        max_len=MAX_LEN,
        use_pos_emb=True,
        use_residual=True,
    ).to(device)

    optimizer = torch.optim.AdamW(base_model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    for epoch in range(1, 16):
        base_model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            logits = base_model(x)
            loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        if epoch % 3 == 0 or epoch == 15:
            val_loss, val_ppl = evaluate(base_model, eval_loaders["All"], criterion, device)
            print(
                f"Epoch {epoch:02d} | Train Loss: {train_loss / len(train_loader):.4f} | "
                f"Test CE: {val_loss:.4f} | Test PPL: {val_ppl:.2f}"
            )

    print("\n--- Porównanie parametrów generacji (Temperature & Top-K) ---")
    for temp, tk in [(0.5, 5), (0.8, 10), (1.2, None)]:
        samples = [generate_name(base_model, device, temperature=temp, top_k=tk) for _ in range(8)]
        print(f"Temp={temp}, top_k={tk}: {samples}")

    # ------------------------------------------
    # CZĘŚĆ 2A: SYMULACJA RLHF (DPO) DLA RÓŻNYCH PRAWDOPODOBIEŃSTW PREFERENCJI
    # ------------------------------------------
    print("\n" + "=" * 60)
    print("CZĘŚĆ 2A: SYMULACJA DPO (PREFERENCJA: IMIONA ŻEŃSKIE NAD MĘSKIE)")
    print("=" * 60)

    print("Stan bazowy przed DPO:")
    base_metrics = [
        f"{name}: CE={evaluate(base_model, loader, criterion, device)[0]:.3f} "
        f"(PPL={evaluate(base_model, loader, criterion, device)[1]:.2f})"
        for name, loader in eval_loaders.items()
    ]
    print("  " + " | ".join(base_metrics))

    f_train_pool = female_names[:-300]
    m_train_pool = male_names[:-300]

    dpo_models_by_prob: dict[float, nn.Module] = {}

    for prob in [0.60, 0.75, 0.90, 1.00]:
        print(f"\n>>> Eksperyment DPO dla prawdopodobieństwa preferencji p = {prob:.0%} <<<")
        pairs = build_simulated_pairs(f_train_pool, m_train_pool, pref_prob=prob, num_pairs=2500)
        pref_loader = DataLoader(PreferenceDataset(pairs), batch_size=64, shuffle=True)

        aligned_model = train_dpo(
            base_model=base_model,
            pref_loader=pref_loader,
            eval_loaders=eval_loaders,
            criterion=criterion,
            device=device,
            epochs=6,
            lr=1e-3,
            beta=0.3,
        )
        dpo_models_by_prob[prob] = aligned_model

        samples = [generate_name(aligned_model, device, temperature=0.8, top_k=8) for _ in range(10)]
        print(f"  Przykładowe generacje (p={prob:.0%}): {samples}")

    # ------------------------------------------
    # CZĘŚĆ 2B: DOUCZANIE NA WŁASNYCH PARACH Z PRAWDZIWYCH GENERACJI
    # ------------------------------------------
    print("\n" + "=" * 60)
    print("CZĘŚĆ 2B: DOUCZANIE NA WŁASNYCH PARACH Z PROBABILISTYCZNYCH GENERACJI")
    print("=" * 60)

    # 1. Generujemy kilkadziesiąt kandydatów z modelu bazowego
    candidates = [generate_name(base_model, device, temperature=0.9, top_k=10) for _ in range(30)]
    print(f"Wygenerowani kandydaci z modelu bazowego:\n{candidates}\n")

    # 2. Budujemy kilkanaście par (preferowane, odrzucone) na podstawie wygenerowanych kandydatów.
    # Heurystyka symulująca ludzką ocenę: wolimy imiona o naturalnej długości (5-8 znaków)
    # zakończone na samogłoskę (np. 'a', 'i', 'e'), odrzucając zbyt krótkie/urywane lub dziwne zbitki.
    valid_cands = [c.lower() for c in set(candidates) if normalize_name(c) is not None]
    good_cands = [c for c in valid_cands if 5 <= len(c) <= 8 and c[-1] in "aei"]
    bad_cands = [c for c in valid_cands if c not in good_cands]

    # Jeśli losowanie dało mało przykładów w którejś grupie, uzupełniamy z puli wygenerowanych
    if len(good_cands) < 4 or len(bad_cands) < 4:
        sorted_by_len = sorted(valid_cands, key=lambda s: abs(len(s) - 6))
        mid = len(sorted_by_len) // 2
        good_cands = sorted_by_len[:mid]
        bad_cands = sorted_by_len[mid:]

    custom_pairs: list[tuple[str, str]] = []
    for i in range(16):
        g = good_cands[i % len(good_cands)]
        b = bad_cands[i % len(bad_cands)]
        if g != b:
            custom_pairs.append((g, b))

    print(f"Zbudowano {len(custom_pairs)} własnych par (chosen, rejected):")
    for c, r in custom_pairs[:8]:
        print(f"  + {c.capitalize():<12}  >  - {r.capitalize()}")

    custom_loader = DataLoader(PreferenceDataset(custom_pairs), batch_size=8, shuffle=True)

    print("\nDouczanie DPO na własnych parach:")
    custom_aligned_model = train_dpo(
        base_model=base_model,
        pref_loader=custom_loader,
        eval_loaders={"All": eval_loaders["All"]},
        criterion=criterion,
        device=device,
        epochs=15,
        lr=1e-3,
        beta=0.3,
    )

    print("\nGeneracje PO douczeniu na własnych parach:")
    final_samples = [generate_name(custom_aligned_model, device, temperature=0.8, top_k=8) for _ in range(15)]
    print(final_samples)


if __name__ == "__main__":
    main()
