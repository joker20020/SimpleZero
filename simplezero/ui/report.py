"""Generate a static HTML report for a SimpleZero run."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from simplezero.storage.debug import read_search_snapshots
from simplezero.storage.games import StoredGame, read_games
from simplezero.storage.samples import read_samples


def generate_report(run_dir: str | Path, output: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    output_path = Path(output) if output else run_dir / "report.html"
    metrics = _read_metrics(run_dir)
    manifest = _read_manifest(run_dir)
    games = read_games(run_dir)
    samples = read_samples(run_dir, limit=50)
    search_snapshots = read_search_snapshots(run_dir, limit=50)
    experiment = _read_json(run_dir / "experiment.json", {})

    latest_training = _latest_payload(metrics, "training.iteration")
    latest_evaluation = _latest_payload(metrics, "evaluation.iteration")
    html_text = _render_html(
        run_dir=run_dir,
        metrics=metrics,
        manifest=manifest,
        games=games,
        samples=samples,
        search_snapshots=search_snapshots,
        experiment=experiment,
        latest_training=latest_training,
        latest_evaluation=latest_evaluation,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return output_path


def _read_metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics" / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _read_manifest(run_dir: Path) -> list[dict]:
    path = run_dir / "checkpoints" / "manifest.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_payload(metrics: list[dict], event_type: str) -> dict:
    matches = [event for event in metrics if event["type"] == event_type]
    return matches[-1]["payload"] if matches else {}


def _series(metrics: list[dict], event_type: str, key: str) -> list[tuple[int, float]]:
    values = []
    for event in metrics:
        if event["type"] != event_type:
            continue
        payload = event["payload"]
        if key in payload:
            values.append((int(event["step"]), float(payload[key])))
    return values


def _render_html(
    run_dir: Path,
    metrics: list[dict],
    manifest: list[dict],
    games: list[StoredGame],
    samples: list[dict],
    search_snapshots: list[dict],
    experiment: dict,
    latest_training: dict,
    latest_evaluation: dict,
) -> str:
    cards = [
        ("Backend", latest_training.get("backend", "n/a")),
        ("Iterations", latest_training.get("iteration", 0)),
        ("Samples", latest_training.get("samples_total", 0)),
        ("States / Steps", latest_training.get("unique_states", latest_training.get("train_steps", 0))),
        ("Loss", _fmt(latest_training.get("loss_total", latest_training.get("value_abs_mean", 0)))),
        ("Avg Game Length", _fmt(latest_training.get("avg_game_length", 0))),
        ("Candidate Score", _fmt(latest_evaluation.get("candidate_score_rate", 0))),
        ("Debug Snapshots", len(search_snapshots)),
        ("Games / Hour", _fmt(latest_training.get("games_per_hour", 0))),
    ]
    latest_game = games[-1] if games else None
    latest_snapshot = search_snapshots[-1] if search_snapshots else None
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SimpleZero Run Report</title>
  <style>
    :root {{
      --ink: #1d252c;
      --muted: #69737d;
      --line: #d8dde3;
      --paper: #f7f5ef;
      --panel: #ffffff;
      --blue: #2364aa;
      --green: #3b7a57;
      --red: #b23a48;
      --gold: #c18c2d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: Inter, "Segoe UI", Arial, sans-serif;
      letter-spacing: 0;
    }}
    header {{
      padding: 28px 32px 16px;
      border-bottom: 1px solid var(--line);
      background: #fffaf0;
    }}
    h1 {{ margin: 0 0 8px; font-size: 30px; font-weight: 760; }}
    h2 {{ margin: 0 0 14px; font-size: 18px; }}
    .subtle {{ color: var(--muted); font-size: 14px; }}
    main {{ padding: 24px 32px 40px; max-width: 1280px; margin: 0 auto; }}
    .grid {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; }}
    .card, section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 8px 24px rgba(29, 37, 44, 0.05);
    }}
    .card {{ padding: 16px; min-height: 92px; }}
    .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; font-weight: 700; }}
    .value {{ margin-top: 10px; font-size: 24px; font-weight: 760; }}
    .content {{ display: grid; grid-template-columns: 1.35fr 0.9fr; gap: 18px; margin-top: 18px; }}
    section {{ padding: 18px; }}
    .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .chart-title {{ color: var(--muted); font-size: 13px; margin-bottom: 8px; font-weight: 700; }}
    svg.chart {{ width: 100%; height: 190px; background: #fbfcfd; border: 1px solid var(--line); border-radius: 6px; }}
    .board {{ display: grid; grid-template-columns: repeat(var(--n), 1fr); width: min(100%, 380px); aspect-ratio: 1; background: #d6aa63; border: 2px solid #8d672f; }}
    .cell {{ position: relative; border-right: 1px solid rgba(79, 52, 20, 0.35); border-bottom: 1px solid rgba(79, 52, 20, 0.35); }}
    .stone {{ position: absolute; inset: 12%; border-radius: 50%; box-shadow: 0 2px 5px rgba(0,0,0,0.28); }}
    .black {{ background: #111; }}
    .white {{ background: #f5f2e9; border: 1px solid #c9c0ad; }}
    .last {{ outline: 3px solid var(--red); outline-offset: -3px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--line); }}
    th {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}
    @media (max-width: 980px) {{
      .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .content {{ grid-template-columns: 1fr; }}
      .charts {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>SimpleZero Run Report</h1>
    <div class="subtle">{html.escape(str(run_dir))} · config {html.escape(str(experiment.get("config_hash", "n/a")))}</div>
  </header>
  <main>
    <div class="grid">{''.join(_render_card(label, value) for label, value in cards)}</div>
    <div class="content">
      <section>
        <h2>Training Signals</h2>
        <div class="charts">
          {_render_chart("Samples", _series(metrics, "training.iteration", "samples_total"), "var(--blue)")}
          {_render_chart("Unique States", _series(metrics, "training.iteration", "unique_states"), "var(--green)")}
          {_render_chart("Total Loss", _series(metrics, "training.iteration", "loss_total"), "var(--red)")}
          {_render_chart("Policy Loss", _series(metrics, "training.iteration", "loss_policy"), "var(--gold)")}
          {_render_chart("Value Loss", _series(metrics, "training.iteration", "loss_value"), "var(--blue)")}
          {_render_chart("Avg Game Length", _series(metrics, "training.iteration", "avg_game_length"), "var(--gold)")}
          {_render_chart("Candidate Score", _series(metrics, "evaluation.iteration", "candidate_score_rate"), "var(--red)")}
          {_render_chart("Positions / Sec", _series(metrics, "training.iteration", "positions_per_second"), "var(--green)")}
          {_render_chart("Samples / Sec", _series(metrics, "training.iteration", "samples_per_second"), "var(--blue)")}
        </div>
      </section>
      <section>
        <h2>Latest Self-Play Game</h2>
        {_render_board(latest_game)}
      </section>
    </div>
    <section style="margin-top:18px">
      <h2>Latest Search Snapshot</h2>
      {_render_search_snapshot(latest_snapshot)}
    </section>
    <section style="margin-top:18px">
      <h2>Recent Samples</h2>
      {_render_samples(samples)}
    </section>
    <section style="margin-top:18px">
      <h2>Checkpoints</h2>
      {_render_checkpoints(manifest)}
    </section>
  </main>
</body>
</html>"""


def _render_card(label: str, value) -> str:
    return f'<div class="card"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(str(value))}</div></div>'


def _render_chart(title: str, points: list[tuple[int, float]], color: str) -> str:
    if not points:
        return f'<div><div class="chart-title">{html.escape(title)}</div><svg class="chart"></svg></div>'

    width = 420
    height = 190
    pad = 24
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    x_span = max(max_x - min_x, 1)
    y_span = max(max_y - min_y, 1e-9)

    coords = []
    for step, value in points:
        x = pad + (step - min_x) / x_span * (width - pad * 2)
        y = height - pad - (value - min_y) / y_span * (height - pad * 2)
        coords.append(f"{x:.1f},{y:.1f}")

    last_value = _fmt(points[-1][1])
    return f"""
    <div>
      <div class="chart-title">{html.escape(title)} - latest {last_value}</div>
      <svg class="chart" viewBox="0 0 {width} {height}" role="img">
        <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#d8dde3"/>
        <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#d8dde3"/>
        <polyline fill="none" stroke="{color}" stroke-width="3" points="{' '.join(coords)}"/>
      </svg>
    </div>"""


def _render_board(game: StoredGame | None) -> str:
    if game is None:
        return '<div class="subtle">No self-play games recorded yet.</div>'
    board_size = game.board_size
    board = [0 for _ in range(board_size * board_size)]
    player = 1
    for action in game.actions:
        if 0 <= action < len(board):
            board[action] = player
        player = -player

    cells = []
    last_action = game.actions[-1] if game.actions else None
    for index, cell in enumerate(board):
        stone = ""
        if cell == 1:
            stone = '<span class="stone black"></span>'
        elif cell == -1:
            stone = '<span class="stone white"></span>'
        last = " last" if index == last_action else ""
        cells.append(f'<div class="cell{last}">{stone}</div>')
    return f"""
    <div class="subtle">iteration {game.iteration}, game {game.game_index}, moves {len(game.actions)}, outcome {_fmt(game.outcome)}</div>
    <div class="board" style="--n:{board_size}; margin-top:14px">{''.join(cells)}</div>"""


def _render_checkpoints(manifest: list[dict]) -> str:
    if not manifest:
        return '<div class="subtle">No checkpoints saved yet.</div>'
    rows = []
    for item in reversed(manifest[-12:]):
        rows.append(
            "<tr>"
            f"<td>{html.escape(item.get('checkpoint_id', ''))}</td>"
            f"<td>{html.escape(item.get('role', ''))}</td>"
            f"<td>{html.escape(item.get('model_type', 'tabular'))}</td>"
            f"<td>{html.escape(str(item.get('iteration', '')))}</td>"
            f"<td>{html.escape(item.get('created_at', ''))}</td>"
            "</tr>"
        )
    return "<table><thead><tr><th>ID</th><th>Role</th><th>Type</th><th>Iteration</th><th>Created</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def _render_search_snapshot(snapshot: dict | None) -> str:
    if snapshot is None:
        return '<div class="subtle">No search snapshots recorded. Run training with --record-search.</div>'
    rows = []
    for item in snapshot.get("actions", [])[:12]:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('action', '')))}</td>"
            f"<td>{_fmt(item.get('prior', 0.0))}</td>"
            f"<td>{html.escape(str(item.get('visits', 0)))}</td>"
            f"<td>{_fmt(item.get('q', 0.0))}</td>"
            f"<td>{_fmt(item.get('final_prob', 0.0))}</td>"
            "</tr>"
        )
    return (
        f'<div class="subtle">iteration {snapshot.get("iteration")}, game {snapshot.get("game_index")}, '
        f'move {snapshot.get("move_index")}, selected {snapshot.get("selected_action")}, '
        f'root value {_fmt(snapshot.get("root_value", 0.0))}</div>'
        "<table style=\"margin-top:12px\"><thead><tr><th>Action</th><th>Prior</th><th>Visits</th><th>Q</th><th>Final Prob</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_samples(samples: list[dict]) -> str:
    if not samples:
        return '<div class="subtle">No samples recorded yet.</div>'
    rows = []
    for sample in reversed(samples[-12:]):
        top = sample.get("top_policy", [])
        top_action = top[0]["action"] if top else ""
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(sample.get('iteration', '')))}</td>"
            f"<td>{html.escape(str(sample.get('game_index', '')))}</td>"
            f"<td>{html.escape(str(sample.get('move_index', '')))}</td>"
            f"<td>{html.escape(str(sample.get('player', '')))}</td>"
            f"<td>{_fmt(sample.get('value', 0.0))}</td>"
            f"<td>{html.escape(str(top_action))}</td>"
            "</tr>"
        )
    return "<table><thead><tr><th>Iteration</th><th>Game</th><th>Move</th><th>Player</th><th>Value</th><th>Top Policy</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a SimpleZero run HTML report.")
    parser.add_argument("--run-dir", default="runs/gomoku-smoke")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(generate_report(args.run_dir, args.output))


if __name__ == "__main__":
    main()
