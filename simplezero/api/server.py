"""FastAPI backend for SimpleZero run inspection, arena, and inference."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from simplezero.games.registry import create_game
from simplezero.games.rendering import render_square_board
from simplezero.inference import infer_move
from simplezero.storage.debug import read_search_snapshots
from simplezero.storage.games import read_games
from simplezero.storage.samples import read_samples
from simplezero.training.arena import available_arena_algorithms, run_arena
from simplezero.training.orchestrator import run_training
from simplezero.ui.dashboard import dashboard_html
from simplezero.ui.report import generate_report


class InferenceMoveRequest(BaseModel):
    run_dir: str = Field(..., description="Run directory containing checkpoints.")
    actions: list[int] = Field(default_factory=list, description="Already played action ids.")
    checkpoint_id: str | None = None
    game_name: str = "gomoku"
    board_size: int = 9
    history_length: int = 8
    simulations: int = 64
    device: str = "cpu"


class PlayStateRequest(BaseModel):
    game_name: str = "gomoku"
    board_size: int = 9
    history_length: int = 8
    actions: list[int] = Field(default_factory=list)


class ArenaMatchRequest(BaseModel):
    run_dir: str
    candidate: str | None = None
    reference: str | None = None
    game_name: str = "gomoku"
    board_size: int = 9
    history_length: int = 8
    games: int = 20
    simulations: int = 64
    device: str = "cpu"
    seed: int = 20260518
    opening_actions: list[int] = Field(default_factory=list)


class TrainingRunRequest(BaseModel):
    run_dir: str = "runs/web-train"
    iterations: int = 1
    games_per_iteration: int = 1
    game_name: str = "tictactoe"
    board_size: int = 3
    history_length: int = 8
    simulations: int = 2
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    exploration_fraction: float = 0.25
    temperature_moves: int = 20
    batch_size: int = 8
    replay_capacity: int = 50_000
    training_steps: int = 1
    evaluation_games: int = 1
    promotion_score_rate: float = 0.55
    backend: str = "tabular"
    device: str = "cpu"
    channels: int = 16
    residual_blocks: int = 1
    value_hidden: int = 64
    train_epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    augment_symmetries: bool = True
    record_search: bool = True
    search_snapshot_limit: int = 8
    seed: int = 20260518
    resume: bool = True


class DemoRunRequest(BaseModel):
    run_dir: str = "runs/web-demo"


class ReportRequest(BaseModel):
    run_dir: str
    output: str | None = None


def create_app(runs_root: str | Path = "runs") -> FastAPI:
    root = Path(runs_root)
    app = FastAPI(
        title="SimpleZero API",
        version="0.1.0",
        description="Inspect AlphaZero training runs, search snapshots, arena matches, and inference.",
    )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return dashboard_html()

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        if not root.exists():
            return []
        return [_run_summary(root, path.name) for path in sorted(root.iterdir()) if path.is_dir()]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        return _run_summary(root, run_id)

    @app.get("/api/runs/{run_id}/metrics")
    def get_metrics(run_id: str) -> list[dict[str, Any]]:
        return _read_jsonl(_run_dir(root, run_id) / "metrics" / "metrics.jsonl")

    @app.get("/api/runs/{run_id}/checkpoints")
    def get_checkpoints(run_id: str) -> list[dict[str, Any]]:
        return _read_json(_run_dir(root, run_id) / "checkpoints" / "manifest.json", [])

    @app.get("/api/runs/{run_id}/games")
    def get_games(run_id: str) -> list[dict[str, Any]]:
        return [asdict(game) for game in read_games(_run_dir(root, run_id))]

    @app.get("/api/runs/{run_id}/games/{game_index}/render")
    def render_game(run_id: str, game_index: int, iteration: int | None = None) -> dict[str, Any]:
        for game in reversed(read_games(_run_dir(root, run_id))):
            if game.game_index != game_index:
                continue
            if iteration is not None and game.iteration != iteration:
                continue
            return asdict(render_square_board(game.board_size, game.actions))
        raise HTTPException(status_code=404, detail="Game not found.")

    @app.get("/api/runs/{run_id}/samples")
    def get_samples(run_id: str, limit: int = Query(default=100, ge=1, le=5000)) -> list[dict]:
        return read_samples(_run_dir(root, run_id), limit=limit)

    @app.get("/api/runs/{run_id}/search")
    def get_search_snapshots(
        run_id: str,
        limit: int = Query(default=200, ge=1, le=5000),
    ) -> list[dict]:
        return read_search_snapshots(_run_dir(root, run_id), limit=limit)

    @app.get("/api/games/{game_id}")
    def get_game(game_id: str, board_size: int = 9, history_length: int = 8) -> dict[str, Any]:
        game = create_game(game_id, board_size=board_size, history_length=history_length)
        initial = game.initial_state()
        return {
            "name": game.name,
            "board_shape": game.board_shape,
            "action_size": game.action_size,
            "input_planes": getattr(game, "input_planes", None),
            "initial_legal_actions": game.legal_actions(initial),
        }

    @app.get("/api/games/{game_id}/moves/{move_index}/search")
    def get_move_search(
        game_id: str,
        move_index: int,
        run_id: str,
        game_index: int | None = None,
        limit: int = Query(default=200, ge=1, le=5000),
    ) -> dict[str, Any]:
        _ = game_id
        snapshots = read_search_snapshots(_run_dir(root, run_id), limit=limit)
        for snapshot in reversed(snapshots):
            if snapshot.get("move_index") != move_index:
                continue
            if game_index is not None and snapshot.get("game_index") != game_index:
                continue
            return snapshot
        raise HTTPException(status_code=404, detail="Search snapshot not found.")

    @app.post("/api/arena/match")
    def post_arena_match(request: ArenaMatchRequest) -> dict[str, Any]:
        try:
            return run_arena(**_model_dump(request))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/arena/algorithms")
    def get_arena_algorithms() -> list[dict[str, str]]:
        return available_arena_algorithms()

    @app.post("/api/inference/move")
    def post_inference_move(request: InferenceMoveRequest) -> dict[str, Any]:
        try:
            return infer_move(**_model_dump(request))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/play/state")
    def post_play_state(request: PlayStateRequest) -> dict[str, Any]:
        payload = _model_dump(request)
        game = create_game(
            payload["game_name"],
            board_size=payload["board_size"],
            history_length=payload["history_length"],
        )
        state = game.initial_state()
        applied_actions: list[int] = []
        for action in payload["actions"]:
            if game.is_terminal(state):
                break
            legal_actions = game.legal_actions(state)
            if action not in legal_actions:
                raise HTTPException(status_code=400, detail=f"Illegal action: {action}")
            state = game.next_state(state, action)
            applied_actions.append(action)

        terminal = game.is_terminal(state)
        outcome = game.outcome(state) if terminal else 0.0
        current_player = game.current_player(state)
        winner = _winner_from_state(game, state) if terminal else 0
        return {
            "game": game.name,
            "board_size": game.board_shape[0],
            "actions": applied_actions,
            "legal_actions": [] if terminal else game.legal_actions(state),
            "current_player": current_player,
            "terminal": terminal,
            "outcome": outcome,
            "winner": winner,
            "board": asdict(render_square_board(game.board_shape[0], applied_actions)),
        }

    @app.post("/api/training/run")
    def post_training_run(request: TrainingRunRequest) -> dict[str, Any]:
        try:
            return run_training(**_model_dump(request))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/demo/run")
    def post_demo_run(request: DemoRunRequest) -> dict[str, Any]:
        payload = _model_dump(request)
        try:
            summary = run_training(
                run_dir=payload["run_dir"],
                game_name="tictactoe",
                board_size=3,
                iterations=1,
                games_per_iteration=1,
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                record_search=True,
            )
            report_path = generate_report(payload["run_dir"])
            return {"summary": summary, "report": str(report_path)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/reports/generate")
    def post_report_generate(request: ReportRequest) -> dict[str, Any]:
        payload = _model_dump(request)
        report_path = generate_report(payload["run_dir"], payload.get("output"))
        return {"report": str(report_path)}

    @app.websocket("/api/runs/{run_id}/events")
    async def run_events(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        metrics_path = _run_dir(root, run_id) / "metrics" / "metrics.jsonl"
        offset = 0
        try:
            while True:
                if metrics_path.exists():
                    text = metrics_path.read_text(encoding="utf-8")
                    lines = [line for line in text.splitlines() if line]
                    for line in lines[offset:]:
                        await websocket.send_json(json.loads(line))
                    offset = len(lines)
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            return

    return app


app = create_app()


def _run_dir(root: Path, run_id: str) -> Path:
    run_dir = root / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run_dir


def _run_summary(root: Path, run_id: str) -> dict[str, Any]:
    run_dir = _run_dir(root, run_id)
    return {
        "run_id": run_id,
        "path": str(run_dir),
        "experiment": _read_json(run_dir / "experiment.json", {}),
        "checkpoints": _read_json(run_dir / "checkpoints" / "manifest.json", []),
        "metrics_count": len(_read_jsonl(run_dir / "metrics" / "metrics.jsonl")),
        "games_count": len(read_games(run_dir)),
        "samples_count": len(read_samples(run_dir, limit=1_000_000)),
        "search_snapshots_count": len(read_search_snapshots(run_dir, limit=1_000_000)),
    }


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _model_dump(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _winner_from_state(game, state) -> int:
    value = game.outcome(state)
    if value == 0.0:
        return 0
    terminal_player = game.current_player(state)
    return terminal_player if value > 0 else -terminal_player


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SimpleZero FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runs-root", default="runs")
    args = parser.parse_args()

    run_server(host=args.host, port=args.port, runs_root=args.runs_root)


def run_server(host: str = "127.0.0.1", port: int = 8000, runs_root: str = "runs") -> None:
    import uvicorn

    uvicorn.run(create_app(runs_root), host=host, port=port)


if __name__ == "__main__":
    main()
