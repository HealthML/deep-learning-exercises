# Deep Learning exercises

Student material for the HPI Deep Learning course, taught by Christoph Lippert
with Noel Danz, Pedro De Macedo Gomes, and Anees Hashmi.

Start with [Week 1: fitting a line](exercises/week01/README.md) and its
[worksheet](exercises/week01/worksheet.md). The repository includes the runnable
experiment, its synthetic data generator, and the lecture figures. It works
independently of the book repository. Instructor notes and worksheet answer keys
are maintained separately.

[Week 2: logistic regression](exercises/week02/README.md) includes a runnable
[student notebook](exercises/week02/logistic_regression.ipynb) and
[classroom worksheet](exercises/week02/worksheet.md) for two 90-minute sessions.
It follows Sections 8–10 of the book using the same bundled two-feature WDBC
dataset, split, and numerical conventions.

Read the rendered [classroom worksheets online](https://healthml.github.io/deep-learning-exercises/).
Updates are published automatically after merging into `main`. For the one-time
Pages setup and the permanent link to add in Moodle, see
[publishing instructions](docs/publishing.md).

## Get the code

```sh
git clone https://github.com/HealthML/deep-learning-exercises.git
cd deep-learning-exercises
```

For an existing checkout, commit or save your own changes before updating with
`git pull --ff-only`. You can change the starter locally or keep experiment copies
under `exercises/week01/output/`.

## Install Python and create an environment

Use [uv](https://docs.astral.sh/uv/) to manage Python and the course packages.
Install it once using the [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/):

### macOS and Linux

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Windows PowerShell

```powershell
winget install --id=astral-sh.uv -e
```

Open a new terminal after installation so `uv` is available on your `PATH`.
Then run these commands from the repository root on **all platforms**:

```sh
uv sync --locked
uv run --locked python tools/check_setup.py
uv run --locked python exercises/week01/starter.py
```

`uv sync --locked` downloads Python 3.11 if needed, creates `.venv`, and installs
the student package in editable mode together with the exact dependency versions
in `uv.lock`. Python 3.11 is the default in `.python-version`; CI also checks
Python 3.12 and 3.13. No separate Python installation or environment activation
is required. Use `uv run --locked python ...` for worksheet commands on every
platform, including Windows PowerShell.

The project selects CPU-only PyTorch wheels on Linux and Windows; macOS uses
PyPI. On macOS, the PyTorch dependency supports Apple Silicon with macOS 11 or
newer. All tensors in Week 1 stay on CPU. The dependency and index settings live
in `pyproject.toml`, so setup and CI use the same choices.

If you already have a `.venv` from the previous setup, `uv sync --locked` updates
it. If it uses a different Python version, uv recreates it for Python 3.11.

## In a new terminal

From the repository root, continue with `uv run --locked python ...`.
After updating the repository with `git pull --ff-only`, run `uv sync --locked`
to apply any dependency changes.

## Notebooks (weeks 2–3, 5–7, 9)

[Week 9: Recognising moving paths](exercises/week09/README.md) combines a GRU coding notebook with two mathematical paper exercises. Explore synthetic cursor paths, prefix predictions, and state handling using the existing CPU environment. Open `exercises/week09/moving_paths.ipynb`; check both unfinished and completed tasks with `uv run --locked python tools/check_week09.py`.


[Week 7: Diffusion image generation](exercises/week7/README.md) pairs a
[session route](exercises/week7/worksheet.qmd) with
`exercises/week7/diffusion.ipynb`. Implement the forward noising process, the
denoising loss, the timestep input of a U-Net, and one DDPM sampling step; then
diagnose and judge the generator. The second session continues with
`exercises/week7/diffusion_sampling.ipynb`: keep the trained network fixed and
compare samplers that need 64, 16 or 4 network evaluations. Both use the same
notebook environment below; data are generated locally and no additional
dependencies are needed. Check the starters and infrastructure with
`uv run --locked python tools/check_week07.py` and
`uv run --locked python tools/check_week07_sampling.py`.

[Week 6: U-Net and transfer learning](exercises/week6/README.md) pairs a
[classroom worksheet](exercises/week6/worksheet.qmd) with
`exercises/week6/transfer_learning_unet.ipynb`. Build a segmentation model,
reuse a classification encoder, compare freezing with fine-tuning, and
investigate skip connections. It uses the same notebook environment below;
data are generated locally and no additional dependencies are needed.

[Week 5: CNNs and residual blocks](exercises/week5/README.md) is a
lab from NumPy convolution and pooling to a trained PyTorch CNN, residual
shortcuts, and translation robustness. Open `exercises/week5/experiments.ipynb`
in the same environment below. Students complete coding gaps; supplied data and
training helpers need no additional dependencies or dataset downloads. Check the
starter and infrastructure with `uv run --locked python tools/check_week05.py`.

Week 3 has a separate [paper worksheet and guided optimization notebook](exercises/week03/README.md)
for a 95-minute session. Its paper and coding tasks are complementary.
Use the same notebook environment below and open `exercises/week03/optimization.ipynb`
instead of the Week 2 notebook. Check it with `uv run --locked python tools/check_week03.py`.

Install the optional notebook tools and open the Week 2 experiments:

```sh
uv sync --locked --group notebook
uv run --locked --group notebook jupyter lab exercises/week02/logistic_regression.ipynb
```

Choose this repository's `.venv` as your notebook kernel if prompted. The
experiments use NumPy and CPU PyTorch; no book package or data download is
required. All cells run as delivered. The test checkpoint is disabled by default
until the model, threshold, and written validation work are frozen. See the
[Week 2 instructions](exercises/week02/README.md).

## Troubleshooting

- **`uv` is not found:** reopen the terminal after installing uv and follow the
  installer's `PATH` instructions.
- **`No module named dlexercises`:** run `uv sync --locked` from the repository
  root and use `uv run --locked python tools/check_setup.py`. The script reports
  the interpreter and package location so you can identify an environment mismatch.
- **The lockfile needs updating:** after changing dependencies, use `uv add`
  (or `uv remove`) and commit both `pyproject.toml` and `uv.lock`. For an intentional
  dependency refresh, run `uv lock --upgrade`, `uv sync --locked`, and the checks
  below before committing the updated lockfile.
- **No plot window:** use `--save fit.png` instead of `--plot`; on Linux servers,
  set `MPLBACKEND=Agg` if needed. A graphical desktop is needed for a plot window.
- **No compatible PyTorch wheel:** use the pinned Python 3.11 environment and
  check your platform against the [official PyTorch installer](https://pytorch.org/get-started/locally/).
- **Quarto or Jupyter is missing:** both are optional for this initial exercise.
  Read the Markdown worksheet and run the Python script directly.

## Files and checks

| Path | Purpose |
|---|---|
| `exercises/week01/starter.py` | Manual parameter trials and guided fitting experiments |
| `exercises/week01/worksheet.md` | Questions and spaces for your explanations |
| `exercises/week01/worksheet.qmd` | Optional Quarto source of the same worksheet |
| `exercises/week01/figures/` | Lecture visuals accompanying the worksheet |
| `src/dlexercises/data.py` | Reproducible synthetic sensor data |
| `pyproject.toml` / `uv.lock` | Dependencies, platform-specific PyTorch index, and exact versions |
| `.python-version` | Default Python version managed by uv |
| `tools/check_setup.py` | Interpreter, dependency, data, and image-export check |
| `tools/smoke_check.py` | Run each experiment mode and check CLI/image behavior |
| `exercises/week02/logistic_regression.ipynb` | Prediction-first experiments for two logistic-regression sessions |
| `exercises/week02/worksheet.md` | Timed pair tasks, individual exit tickets, and optional depth |
| `src/dlexercises/week02.py` | Transparent logistic loss, derivatives, fitting, and evaluation helpers |
| `src/dlexercises/datasets/wdbc/` | Bundled two-feature data with attribution and checksums |
| `tools/check_week02.py` | Execute all notebook cells and check data, derivatives, solvers, and test protection |

You can run the repository checks with:

```sh
uv run --locked python -m compileall -q src exercises tools
uv run --locked python tools/smoke_check.py
uv run --locked python tools/check_week02.py
```

## Attribution and license

Week 1 material is adapted from HealthML/deep-learning-book at commit
`7919dce810877339178c33725e17959c83c02d47` by Christoph Lippert and contributors.
The dataset and equations match the course book and slides. See [LICENSE.md](LICENSE.md):
original source code is MIT; prose, exercises, and figures are CC BY-SA 4.0.

Week 2 material and helpers are adapted from Chapter 02 of the same book at
commit `7803e0bcbbe1b20d7563db09cee97f4976242e6b`. WDBC data is CC BY 4.0;
the bundled data notes credit Wolberg, Mangasarian, Street, and Street and record
the UCI DOI, exact extraction, checksums, and book split.
