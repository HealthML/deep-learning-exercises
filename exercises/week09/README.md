# Week 9: RNNs and GRUs

Explore recurrent states, GRU predictions, and gradient flow through time.

From the repository root:

```sh
uv sync --locked --group notebook
uv run --locked --group notebook jupyter lab exercises/week09/moving_paths.ipynb
```

In VS Code, select the repository's `.venv` interpreter.

- [Gradient flow](gradient_flow.ipynb): BPTT, GRU retention, and clipping.
- [Monday RNN notebook](week09_monday_rnn.ipynb): recurrent updates and manual BPTT.
- [Moving paths](moving_paths.ipynb): coding tasks and visual experiments.
- [Paper worksheet](worksheet.qmd): direction, retention, and derivatives.

The notebook includes a reference model so you can explore while completing the coding tasks. It runs on CPU with locally generated data.

To open the gradient experiments instead, replace `moving_paths.ipynb` in the launch command with `gradient_flow.ipynb`.
