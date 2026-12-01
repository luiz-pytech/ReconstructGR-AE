"""Autoencoder convolucional 1D com gargalo (vetor latente de poucas dimensões).

Diferença em relação ao autoencoder da DCA3606: lá o encoder terminava em
16 canais × (janela/4) posições, ou seja, 256 valores para uma janela de 64
amostras (o "latente" era maior que a entrada). Aqui o encoder termina em uma
camada linear que produz um vetor z de `latent_dim` dimensões, o que força o
modelo a resumir a forma da curva e permite agrupar janelas nesse espaço.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _up_block(ch_in: int, ch_out: int) -> list[nn.Module]:
    """Bloco do decoder que dobra o comprimento do sinal: interpolação linear ×2
    seguida de uma Conv1d comum. Evita o "checkerboard artifact" (dentes de alta
    frequência) que uma ConvTranspose1d com stride 2 produziria (Odena, Dumoulin
    e Olah, 2016, "Deconvolution and Checkerboard Artifacts").
    """
    return [nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(ch_in, ch_out, kernel_size=5, padding=2)]


class BottleneckAutoencoder(nn.Module):
    """Entrada (batch, 1, window_size) → z (batch, latent_dim) → (batch, 1, window_size).

    Cada bloco convolucional reduz o comprimento pela metade, então window_size
    precisa ser divisível por 2 ** len(channels). O decoder volta ao tamanho
    original com interpolação + Conv1d (ver `_up_block`).
    """

    def __init__(
        self,
        window_size: int = 64,
        latent_dim: int = 8,
        channels: tuple[int, ...] = (16, 32, 64),
    ):
        super().__init__()
        factor = 2 ** len(channels)
        if window_size % factor != 0:
            raise ValueError(f"window_size deve ser divisível por {factor}.")
        self.window_size = window_size
        self.latent_dim = latent_dim
        self.channels = tuple(channels)
        self._reduced_shape = (channels[-1], window_size // factor)
        flat = channels[-1] * (window_size // factor)

        enc, in_ch = [], 1
        for ch in channels:
            enc += [nn.Conv1d(in_ch, ch, kernel_size=5, stride=2, padding=2), nn.BatchNorm1d(ch), nn.ReLU()]
            in_ch = ch
        self.conv_encoder = nn.Sequential(*enc)
        self.to_latent = nn.Linear(flat, latent_dim)

        self.from_latent = nn.Sequential(nn.Linear(latent_dim, flat), nn.ReLU())
        dec, rev = [], list(reversed(channels))
        for ch_in, ch_out in zip(rev, rev[1:]):
            dec += [*_up_block(ch_in, ch_out), nn.BatchNorm1d(ch_out), nn.ReLU()]
        dec += _up_block(rev[-1], 1)
        self.conv_decoder = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.conv_encoder(x).flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.conv_decoder(self.from_latent(z).view(-1, *self._reduced_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0


def _to_tensor(windows: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(windows, dtype=torch.float32).unsqueeze(1)  # (N, 1, W)


@torch.no_grad()
def _mean_loss(model: nn.Module, x: torch.Tensor, batch_size: int, device: str) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size].to(device)
        total += nn.functional.mse_loss(model(batch), batch, reduction="sum").item()
    return total / x.numel()


def train_autoencoder(
    model: BottleneckAutoencoder,
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 10,
    seed: int = 42,
    device: str | None = None,
    verbose: bool = True,
) -> TrainHistory:
    """Treina com MSE e early stopping na validação; restaura os melhores pesos."""
    set_seed(seed)
    device = device or default_device()
    model.to(device)

    loader = DataLoader(TensorDataset(_to_tensor(train_windows)), batch_size=batch_size, shuffle=True)
    val_tensor = _to_tensor(val_windows)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    history = TrainHistory()
    best_val, best_state, waited = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        running, count = 0.0, 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(batch)
            count += len(batch)

        train_loss = running / count
        val_loss = _mean_loss(model, val_tensor, batch_size * 8, device)
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)

        if val_loss < best_val:
            best_val, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
            history.best_epoch = epoch
        else:
            waited += 1

        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"[d={model.latent_dim} época {epoch:03d}] treino={train_loss:.4f} val={val_loss:.4f}")
        if waited >= patience:
            if verbose:
                print(f"[d={model.latent_dim}] early stopping na época {epoch} (melhor: {history.best_epoch})")
            break

    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def encode(model: BottleneckAutoencoder, windows: np.ndarray, batch_size: int = 1024, device: str | None = None) -> np.ndarray:
    """Janelas (N, W) → vetores latentes (N, latent_dim)."""
    device = device or default_device()
    model.to(device).eval()
    x = _to_tensor(windows)
    return np.concatenate([model.encode(x[s : s + batch_size].to(device)).cpu().numpy() for s in range(0, len(x), batch_size)])


@torch.no_grad()
def reconstruct(model: BottleneckAutoencoder, windows: np.ndarray, batch_size: int = 1024, device: str | None = None) -> np.ndarray:
    """Janelas (N, W) → janelas reconstruídas (N, W), no mesmo espaço normalizado."""
    device = device or default_device()
    model.to(device).eval()
    x = _to_tensor(windows)
    out = [model(x[s : s + batch_size].to(device)).squeeze(1).cpu().numpy() for s in range(0, len(x), batch_size)]
    return np.concatenate(out)


def save_model(model: BottleneckAutoencoder, history: TrainHistory, path) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "window_size": model.window_size,
            "latent_dim": model.latent_dim,
            "channels": model.channels,
            "history": history.__dict__,
        },
        path,
    )


def load_model(path) -> tuple[BottleneckAutoencoder, TrainHistory]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = BottleneckAutoencoder(ckpt["window_size"], ckpt["latent_dim"], tuple(ckpt["channels"]))
    model.load_state_dict(ckpt["state_dict"])
    return model, TrainHistory(**ckpt["history"])
