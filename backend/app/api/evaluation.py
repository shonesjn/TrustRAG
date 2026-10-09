"""Evaluation benchmark results and plot endpoints for the TrustRAG dashboard."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.evaluation.experiment_runner import PLOTS_DIR, RESULTS_PATH, run_m9_experiments

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/results")
def get_evaluation_results() -> dict[str, object]:
    """Return saved M9 benchmark & ablation results (running them if missing)."""
    if not RESULTS_PATH.exists():
        return run_m9_experiments()
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@router.post("/run")
def trigger_evaluation_run() -> dict[str, object]:
    """Re-run M9 baseline comparisons, ablations, and plot generation."""
    return run_m9_experiments()


@router.get("/plots/{plot_name}")
def get_evaluation_plot(plot_name: str) -> FileResponse:
    """Serve a generated matplotlib evaluation plot PNG."""
    safe_name = Path(plot_name).name
    target = PLOTS_DIR / safe_name
    if not target.exists() or target.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Plot not found.")
    return FileResponse(target, media_type="image/png")
