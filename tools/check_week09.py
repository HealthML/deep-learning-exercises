"""Execute the untouched starter and completed Week 9 tasks on CPU."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dlexercises.week09 import PathGRU, make_paths, make_path, train, accuracy

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--build-reference', action='store_true')
args = parser.parse_args()
torch.set_num_threads(1)
weights = ROOT / 'exercises/week09/reference_weights.npz'
if args.build_reference:
    torch.manual_seed(21)
    model = PathGRU()
    x, y = make_paths(600, seed=901)
    start = time.perf_counter()
    train(model, x, y)
    np.savez_compressed(weights, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    print(f'Reference built in {time.perf_counter() - start:.1f}s')
    x, y = make_paths(300, seed=902)
    assert accuracy(model, x, y) > .9, 'Reference did not learn familiar paths.'

# Invariants independent of any trained model.
x, y = make_paths(12, seed=11)
x2, y2 = make_paths(12, seed=11)
assert torch.equal(x, x2) and torch.equal(y, y2)
assert x.shape == (12, 48, 2) and sorted(y.unique().tolist()) == [0, 1, 2]
a = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
b = a[::-1]
for points, expected in [(a, 3), (b, -3)]:
    assert np.allclose(points.mean(0), 0)
    assert np.sum(points[:-1, 0] * points[1:, 1] - points[:-1, 1] * points[1:, 0]) == expected
assert np.isclose(.9**3, .729) and np.isclose(.9*.729-.1, .5561)

notebook = json.loads((ROOT / 'exercises/week09/moving_paths.ipynb').read_text())

def execute(completed):
    ns = {}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        task = cell['metadata'].get('exercise')
        if completed and task == 'model':
            source = source.replace('self.recurrent = None', 'self.recurrent = nn.GRU(2, 24, batch_first=True)')
            source = source.replace('self.head = None', 'self.head = nn.Linear(24, 3)')
            source = source.replace('result = None', 'result = self.recurrent(x, h)')
        elif completed and task == 'loss':
            source = source.replace('return None  # TODO:', 'return F.cross_entropy(logits[:, -1], labels)  # TODO:')
        elif completed and task == 'stream':
            source = source.replace('model(chunk, None)', 'model(chunk, h)')
        exec(compile(source, cell['id'], 'exec'), ns)
        plt.close('all')
    paired, targets = ns['memory_paths'](pairs=4, tail=16, seed=900)
    torch.testing.assert_close(paired[::2, 24:], paired[1::2, 24:])
    torch.testing.assert_close(paired[::2, :24].flip(1), paired[1::2, :24])
    assert all(score == 0.5 for score in ns['reset_scores'])
    assert min(ns['retained_scores'][:4]) > 0.9
    whole, _ = ns['memory_model'](paired)
    _, state = ns['memory_model'](paired[:, :24])
    tail, _ = ns['memory_model'](paired[:, 24:], state)
    torch.testing.assert_close(whole[:, 24:], tail)
    assert ns['model_ready'] == completed and ns['loss_ready'] == completed
    assert ns['difference'] < 1e-5 if completed else ns['difference'] > 1e-4
    if completed:
        assert accuracy(ns['student'], ns['val_x'], ns['val_y']) > .9
        # A stronger loss check catches averaging across time instead of using the last step.
        logits = torch.randn(4, 9, 3, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 0])
        loss = ns['final_path_loss'](logits, labels)
        grad, = torch.autograd.grad(loss, logits)
        assert torch.count_nonzero(grad[:, :-1]) == 0
        for length in (7, 48, 53):
            path = make_path(1, steps=length)
            full, _ = ns['student'](path[None])
            chunked = ns['stream_path'](ns['student'], path)
            torch.testing.assert_close(full, chunked, atol=1e-5, rtol=1e-5)
        # Also execute the optional prefix-training route.
        torch.manual_seed(21)
        prefix_model = PathGRU()
        train(prefix_model, ns['train_x'], ns['train_y'], prefix_training=True)
        assert np.isfinite(accuracy(prefix_model, ns['val_x'][:, :12], ns['val_y']))
    return ns

# Save figures so visual checking does not need a GUI.
figure_dir = Path('/tmp/week09-check-figures')
figure_dir.mkdir(exist_ok=True)
figure_counter = 0
def capture():
    global figure_counter
    figure_counter += 1
    plt.savefig(figure_dir / f'figure-{figure_counter}.png', dpi=110)
plt.show = capture
start = time.perf_counter()
execute(False)
execute(True)
print(f'All checks passed in {time.perf_counter() - start:.1f}s. Figures: {figure_dir}')
