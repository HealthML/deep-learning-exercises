"""Synthetic moving paths and CPU helpers for the Week 9 classroom notebook."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

NAMES = ('Clockwise', 'Counterclockwise', 'Zigzag')
COLORS = ('#0072B2', '#D55E00', '#009E73')


def make_paths(count=600, steps=48, seed=9, broader=False):
    """Independent paths; x[:, t] is a position, not an image or a velocity."""
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % 3
    rng.shuffle(labels)
    paths = []
    for label in labels:
        phase = rng.uniform(-np.pi, np.pi) if broader else rng.uniform(-0.15, 0.15)
        scale = rng.uniform(0.65, 1.4) if broader else rng.uniform(0.85, 1.15)
        exponent = rng.uniform(0.55, 1.8) if broader else 1.0
        noise = rng.uniform(0.01, 0.06) if broader else 0.02
        paths.append(make_path(int(label), steps, phase, scale, noise, exponent,
                               int(rng.integers(2**31))))
    return torch.stack(paths), torch.tensor(labels, dtype=torch.long)


def make_path(label=0, steps=48, phase=0., scale=1., noise=0.02, exponent=1., seed=100):
    if label not in range(3) or steps < 2 or scale <= 0 or noise < 0 or exponent <= 0:
        raise ValueError('Use class 0–2, at least two steps, positive scale/exponent and nonnegative noise.')
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, steps) ** exponent
    if label < 2:
        angle = phase + (-1 if label == 0 else 1) * 2 * np.pi * u
        xy = np.column_stack([np.cos(angle), np.sin(angle)])
    else:
        xy = np.column_stack([0.7 * np.sin(6 * np.pi * u), 2 * u - 1])
        rotation = np.array([[np.cos(phase), -np.sin(phase)],
                             [np.sin(phase), np.cos(phase)]])
        xy = xy @ rotation.T
    return torch.tensor(scale * xy + rng.normal(0, noise, xy.shape), dtype=torch.float32)


class PathGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(2, 24, batch_first=True)
        self.head = nn.Linear(24, 3)

    def forward(self, x, h=None):
        states, h = self.recurrent(x, h)
        return self.head(states), h


def train(model, x, y, updates=180, seed=12, prefix_training=False):
    """Cross-entropy at one endpoint per batch. Inputs remain on CPU."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for _ in range(updates):
        rows = torch.randint(len(x), (32,), generator=rng)
        end = int(torch.randint(8, x.shape[1] + 1, (), generator=rng)) if prefix_training else x.shape[1]
        optimizer.zero_grad()
        logits, _ = model(x[rows, :end])
        loss = nn.functional.cross_entropy(logits[:, -1], y[rows])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    logits, _ = model(x)
    return (logits[:, -1].argmax(-1) == y).float().mean().item()


def load_reference(path):
    model = PathGRU()
    with np.load(Path(path), allow_pickle=False) as archive:
        model.load_state_dict({key: torch.from_numpy(archive[key].copy()) for key in archive.files})
    return model.eval()


@torch.no_grad()
def inspect_path(model, path, label, visible_steps=None):
    model.eval()
    end = len(path) if visible_steps is None else max(1, min(int(visible_steps), len(path)))
    logits, _ = model(path[None])
    probabilities = logits[0].softmax(-1).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    seen = path[:end].numpy()
    axes[0].plot(seen[:, 0], seen[:, 1], color=COLORS[label], lw=2)
    axes[0].scatter(*seen[0], marker='s', color='black', label='Start')
    axes[0].scatter(*seen[-1], color=COLORS[label], s=60, label='Current position')
    extent = max(1.6, float(path.abs().max()) + .2)
    axes[0].set(xlim=(-extent, extent), ylim=(-extent, extent), xlabel='x', ylabel='y',
                title=f'{NAMES[label]}: {end} of {len(path)} positions')
    axes[0].set_aspect('equal')
    axes[0].legend(fontsize=8)
    for j, name in enumerate(NAMES):
        axes[1].plot(np.arange(1, end + 1), probabilities[:end, j], color=COLORS[j], label=name)
    axes[1].set(xlim=(1, len(path)), ylim=(0, 1), xlabel='Positions observed',
                ylabel='Predicted probability', title='Predictions from each prefix')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    fig.tight_layout()
    plt.show()
    print('Current prediction:', NAMES[int(probabilities[end - 1].argmax())])


def memory_paths(pairs=32, tail=20, seed=1):
    """Opposite-direction pairs with identical endpoints and identical tails.

    Labels are balanced within every pair. Noise is reversed with the loop,
    so neither its set of positions nor its tail identifies the direction.
    """
    if pairs < 1 or tail < 0:
        raise ValueError("Use positive pairs and a nonnegative tail length.")
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, 24)
    paths = []
    for _ in range(pairs):
        scale = rng.uniform(0.8, 1.2)
        noise = rng.normal(0, 0.02, (24, 2))
        noise[[0, -1]] = 0
        loop = scale * np.column_stack([np.cos(angles), np.sin(angles)]) + noise
        loop[-1] = loop[0]
        # Each extra step extends the same straight tail.
        ending = np.column_stack([
            scale + np.arange(1, tail + 1) * 0.025, np.zeros(tail)
        ])
        paths.extend([np.concatenate([loop[::-1], ending]),
                      np.concatenate([loop, ending])])
    return (torch.tensor(np.array(paths), dtype=torch.float32),
            torch.tensor([0, 1] * pairs, dtype=torch.long))


class MemoryGRU(nn.Module):
    """Same hidden size as PathGRU, with two direction classes."""
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(2, 24, batch_first=True)
        self.head = nn.Linear(24, 2)

    def forward(self, x, h=None):
        states, h = self.recurrent(x, h)
        return self.head(states), h


def train_memory(model, updates=300, seed=12):
    """Train on fresh balanced pairs, with tail lengths sampled from 0 to 32.

    Every batch uses a common length, so no padding is needed. Loss is at
    the final position only. The data RNG is independent of initialization.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    rng = np.random.default_rng(seed)
    model.train()
    for update in range(updates):
        tail = int(rng.integers(0, 33))
        x, y = memory_paths(16, tail, seed + update)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits[:, -1], y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
