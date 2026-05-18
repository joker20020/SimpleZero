# SimpleZero

SimpleZero is an extensible AlphaZero-style project that starts with Gomoku.

The current implementation focuses on the first runnable slice:

- a reusable game interface;
- Gomoku rules and symmetry transforms;
- a generic MCTS implementation;
- a self-play sample generator;
- tests that can be run with `uv`.

## Quick Start

```powershell
uv sync
uv run python main.py demo --run-dir runs/demo
uv run python main.py serve --host 127.0.0.1 --port 8000 --runs-root runs
```

Open the console at `http://127.0.0.1:8000/`.

The web console provides localized Chinese/English controls for every main CLI
workflow: train, demo, report generation, inference, and arena matches. The
training page exposes search, optimizer, and neural network parameters such as
channels, residual blocks, value hidden size, learning rate, weight decay, and
symmetry augmentation.

Common commands:

```powershell
uv run python main.py train --backend torch --device cuda --game gomoku --board-size 9 --iterations 2 --games-per-iteration 4 --simulations 64 --batch-size 64 --record-search
uv run python main.py report --run-dir runs/demo
uv run python main.py infer --run-dir runs/demo --game tictactoe --board-size 3 --actions 0,4
uv run python main.py arena --run-dir runs/demo --game tictactoe --board-size 3 --games 10
uv run python -m unittest discover -s tests
```

## Neural Network Backend

The default backend is dependency-light and tabular. To train a small PyTorch
policy-value ResNet:

```powershell
uv sync --extra train
uv run python -m simplezero.training.orchestrator --backend torch --game gomoku --board-size 5 --iterations 1 --games-per-iteration 1 --simulations 8 --batch-size 16 --channels 32 --residual-blocks 2 --value-hidden 128 --weight-decay 0.0001
```

Training uses board symmetry augmentation by default. For square games such as
Gomoku and Tic-tac-toe, each sampled position is expanded through the eight
rotation/reflection symmetries before it reaches the trainer. Use
`--no-augment-symmetries` when you need a raw-sample debugging run.

The replay window is bounded by `replay_capacity`. In-memory training samples
use this cap directly, and `samples/samples.jsonl` is compacted after every
training iteration so old positions do not accumulate on disk or reappear after
resume.

The self-play target policy follows the AlphaGo Zero/AlphaZero visit-count
target: root visit counts are transformed by the active temperature before they
are stored as `pi`. Each training iteration can run multiple replay updates with
`--training-steps`, matching the paper-style loop of sampling mini-batches from
recent self-play data.

Use `--device cuda` after confirming CUDA works:

```powershell
uv run python -c "import torch; print(torch.cuda.is_available())"
uv run python -m simplezero.training.orchestrator --backend torch --device cuda --game gomoku --board-size 9 --iterations 2 --games-per-iteration 4 --simulations 64 --batch-size 64
```

On Windows, if importing PyTorch fails while loading `c10.dll`, prefer a CPU wheel
for local smoke tests:

```powershell
uv pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cpu
uv run python -c "import torch; print(torch.__version__)"
```

## FastAPI Backend

Install the API extra and start the backend:

```powershell
uv sync --extra api
uv run python -m simplezero.api.server --host 127.0.0.1 --port 8000 --runs-root runs
```

Open the console at `http://127.0.0.1:8000/`.

Useful endpoints:

- `GET /api/runs`
- `GET /api/runs/{run_id}/metrics`
- `GET /api/runs/{run_id}/checkpoints`
- `GET /api/runs/{run_id}/games`
- `GET /api/runs/{run_id}/samples`
- `GET /api/runs/{run_id}/search`
- `GET /api/games/{game_id}`
- `GET /api/games/{game_id}/moves/{move_index}/search?run_id=...`
- `POST /api/inference/move`
- `POST /api/arena/match`
- `WS /api/runs/{run_id}/events`

See [docs/alphazero-architecture.md](docs/alphazero-architecture.md) for the full design.
