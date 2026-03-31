#!/usr/bin/env python3
"""
Generate a self-contained HTML dashboard for a nanodiscover run.

Usage:
    python generate_dashboard.py <run_folder> [--output <path>]

Examples:
    python generate_dashboard.py logs/run_ac1_nanodiscover
    python generate_dashboard.py logs/run_ac1_nanodiscover --output my_dashboard.html
    python generate_dashboard.py /absolute/path/to/run_folder -o report.html

The run folder should contain epoch subdirectories (epoch000, epoch001, ...)
each with some subset of: training.json, sampler.json, archive.json, evaluation.json.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def extract_training(epoch_dir: str) -> dict | None:
    path = os.path.join(epoch_dir, "training.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        t = json.load(f)
    return {
        "metrics": t.get("metrics", {}),
        "skipped": t.get("skipped", False),
    }


def extract_sampler(epoch_dir: str) -> dict | None:
    path = os.path.join(epoch_dir, "sampler.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        s = json.load(f)
    return {
        "puct_T": s.get("puct_T", 0),
        "num_nodes": len(s.get("puct_n", {})),
        "puct_n": s.get("puct_n", {}),
        "puct_m": s.get("puct_m", {}),
    }


def extract_archive(epoch_dir: str) -> dict | None:
    path = os.path.join(epoch_dir, "archive.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        a = json.load(f)

    initial = a.get("initial_states", [])
    states = a.get("states", [])
    seen_ids: set[str] = set()
    all_states = []
    for s in states:
        if s["id"] not in seen_ids:
            seen_ids.add(s["id"])
            all_states.append(s)
    for s in initial:
        if s["id"] not in seen_ids:
            seen_ids.add(s["id"])
            all_states.append(s)
    values = [s["value"] for s in all_states if "value" in s]

    # Depth distribution
    depths = {}
    for s in all_states:
        d = len(s.get("parents", []))
        depths[d] = depths.get(d, 0) + 1

    # Tree nodes (with detail for interactive viz)
    tree_nodes = []
    for s in all_states:
        payload = s.get("task_payload", {})
        code = payload.get("code", "")
        node = {
            "id": s["id"][:8],
            "full_id": s["id"],
            "value": s.get("value"),
            "epoch": s.get("epoch", -1),
            "parent": s["parents"][0]["id"][:8] if s.get("parents") else None,
            "parent_full_id": s["parents"][0]["id"] if s.get("parents") else None,
            "parent_values": s.get("parent_values", []),
            "depth": len(s.get("parents", [])),
            "code": code.strip().removeprefix("```python").removesuffix("```").strip(),
            "code_length": len(code),
            "stdout_preview": (payload.get("stdout", "") or "")[:200],
        }
        tree_nodes.append(node)

    return {
        "num_initial_states": len(initial),
        "num_states": len(all_states),
        "values": values,
        "value_min": min(values) if values else None,
        "value_max": max(values) if values else None,
        "value_mean": sum(values) / len(values) if values else None,
        "depth_distribution": depths,
        "tree_nodes": tree_nodes,
    }


def extract_evaluation(epoch_dir: str) -> dict | None:
    path = os.path.join(epoch_dir, "evaluation.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        ev = json.load(f)

    rollouts = ev.get("evaluated", [])
    rewards = [r["reward"] for r in rollouts]
    correctnesses = [r["correctness"] for r in rollouts]
    raw_scores = [r["raw_score"] for r in rollouts if r.get("raw_score") is not None]
    # Rollout lengths in tokens (completion only).
    rollout_lengths = [len(r["completion_token_ids"])
                       for r in rollouts if "completion_token_ids" in r]
    # Prompt lengths in tokens.
    prompt_lengths = [len(r["prompt_token_ids"])
                      for r in rollouts if "prompt_token_ids" in r]

    # Per-seed stats
    seed_stats: dict[str, dict] = {}
    for r in rollouts:
        sid = r["seed_state"]["id"][:8] if isinstance(r.get("seed_state"), dict) else "unknown"
        if sid not in seed_stats:
            seed_stats[sid] = {"rewards": [], "correctnesses": [], "raw_scores": [], "lengths": [], "prompt_lengths": []}
        seed_stats[sid]["rewards"].append(r["reward"])
        seed_stats[sid]["correctnesses"].append(r["correctness"])
        if r.get("raw_score") is not None:
            seed_stats[sid]["raw_scores"].append(r["raw_score"])
        if "completion_token_ids" in r:
            seed_stats[sid]["lengths"].append(len(r["completion_token_ids"]))
        if "prompt_token_ids" in r:
            seed_stats[sid]["prompt_lengths"].append(len(r["prompt_token_ids"]))

    per_seed = []
    for sid, stats in seed_stats.items():
        rews = stats["rewards"]
        corr = stats["correctnesses"]
        rs = stats["raw_scores"]
        ls = stats["lengths"]
        pl = stats["prompt_lengths"]
        per_seed.append({
            "seed_id": sid,
            "num_rollouts": len(rews),
            "correct_count": sum(1 for c in corr if c > 0),
            "reward_mean": sum(rews) / len(rews) if rews else 0,
            "reward_max": max(rews) if rews else 0,
            "raw_score_min": min(rs) if rs else None,
            "raw_score_max": max(rs) if rs else None,
            "length_mean": sum(ls) / len(ls) if ls else None,
            "length_min": min(ls) if ls else None,
            "length_max": max(ls) if ls else None,
            "prompt_length": pl[0] if pl else None,
        })

    return {
        "total_rollouts": len(rollouts),
        "correct_count": sum(1 for c in correctnesses if c > 0),
        "correct_rate": sum(1 for c in correctnesses if c > 0) / len(correctnesses) if correctnesses else 0,
        "reward_min": min(rewards) if rewards else 0,
        "reward_max": max(rewards) if rewards else 0,
        "reward_mean": sum(rewards) / len(rewards) if rewards else 0,
        "reward_distribution": {
            "zero": sum(1 for r in rewards if r == 0),
            "low": sum(1 for r in rewards if 0 < r <= 0.25),
            "mid": sum(1 for r in rewards if 0.25 < r <= 0.5),
            "high": sum(1 for r in rewards if r > 0.5),
        },
        "raw_score_min": min(raw_scores) if raw_scores else None,
        "raw_score_max": max(raw_scores) if raw_scores else None,
        "rollout_lengths": rollout_lengths,
        "length_mean": sum(rollout_lengths) / len(rollout_lengths) if rollout_lengths else None,
        "length_min": min(rollout_lengths) if rollout_lengths else None,
        "length_max": max(rollout_lengths) if rollout_lengths else None,
        "prompt_length_mean": sum(prompt_lengths) / len(prompt_lengths) if prompt_lengths else None,
        "prompt_length_min": min(prompt_lengths) if prompt_lengths else None,
        "prompt_length_max": max(prompt_lengths) if prompt_lengths else None,
        "per_seed": per_seed,
    }


_EMPTY_TRAINING = ({}, True)
_EMPTY_SAMPLER = {"puct_T": 0, "num_nodes": 0, "puct_n": {}, "puct_m": {}}
_EMPTY_ARCHIVE = {
    "num_initial_states": 0, "num_states": 0, "values": [],
    "value_min": None, "value_max": None, "value_mean": None,
    "depth_distribution": {}, "tree_nodes": [],
}
_EMPTY_EVALUATION = {
    "total_rollouts": 0, "correct_count": 0, "correct_rate": 0,
    "reward_min": 0, "reward_max": 0, "reward_mean": 0,
    "reward_distribution": {"zero": 0, "low": 0, "mid": 0, "high": 0},
    "raw_score_min": None, "raw_score_max": None,
    "rollout_lengths": [], "length_mean": None, "length_min": None, "length_max": None,
    "prompt_length_mean": None, "prompt_length_min": None, "prompt_length_max": None,
    "per_seed": [],
}

# The 4 extractors keyed by name, used for parallel dispatch.
_EXTRACTORS = {
    "training": extract_training,
    "sampler": extract_sampler,
    "archive": extract_archive,
    "evaluation": extract_evaluation,
}


def _assemble_epoch(epoch_num: int, results: dict) -> dict:
    """Assemble an epoch dict from the 4 extractor results."""
    epoch_data: dict = {"epoch": epoch_num}

    training = results["training"]
    if training:
        epoch_data["training"] = training["metrics"]
        epoch_data["training_skipped"] = training["skipped"]
    else:
        epoch_data["training"], epoch_data["training_skipped"] = _EMPTY_TRAINING

    epoch_data["sampler"] = results["sampler"] or _EMPTY_SAMPLER
    epoch_data["archive"] = results["archive"] or _EMPTY_ARCHIVE
    epoch_data["evaluation"] = results["evaluation"] or _EMPTY_EVALUATION

    return epoch_data


class _Progress:
    """Minimal terminal progress display using ANSI escapes.

    Renders a header line, a progress bar, and one status line per epoch.
    Redraws in-place by moving the cursor up after each update.
    """

    ERASE_LINE = "\033[2K"
    CURSOR_UP  = "\033[A"
    BOLD       = "\033[1m"
    DIM        = "\033[2m"
    GREEN      = "\033[32m"
    CYAN       = "\033[36m"
    YELLOW     = "\033[33m"
    RESET      = "\033[0m"

    # Block characters for sub-cell resolution (eighths).
    BAR_CHARS = " ▏▎▍▌▋▊▉█"

    def __init__(self, n_epochs: int, n_files: int, max_workers: int,
                 stream=sys.stderr):
        self.n_epochs = n_epochs
        self.n_files = n_files
        self.total = n_epochs * n_files
        self.max_workers = max_workers
        self.stream = stream
        self.is_tty = hasattr(stream, "isatty") and stream.isatty()
        self.width = shutil.get_terminal_size((80, 24)).columns
        self.done = 0
        self.t0 = time.monotonic()
        # per-epoch: set of completed file names
        self.epoch_done: dict[int, set[str]] = {}
        self.epoch_nums: list[int] = []
        # total lines we printed last time (so we can erase them)
        self._last_lines = 0

    def set_epochs(self, epoch_nums: list[int]):
        self.epoch_nums = sorted(epoch_nums)
        self.epoch_done = {e: set() for e in self.epoch_nums}

    def update(self, epoch_num: int, file_name: str):
        self.epoch_done[epoch_num].add(file_name)
        self.done += 1
        self._draw()

    def finish(self):
        """Print final summary (non-overwriting)."""
        elapsed = time.monotonic() - self.t0
        if self.is_tty:
            self._move_up(self._last_lines)
            self._clear_below()
        self._w(f"{self.GREEN}✓{self.RESET} {self.BOLD}{self.total}/{self.total}"
                f"{self.RESET} tasks complete in {elapsed:.1f}s "
                f"({self.max_workers} workers)\n")

    # -- internals --

    def _w(self, text: str):
        self.stream.write(text)
        self.stream.flush()

    def _move_up(self, n: int):
        if n > 0:
            self._w(self.CURSOR_UP * n)

    def _clear_below(self):
        """Erase from cursor to end of screen."""
        self._w("\033[J")

    def _bar(self, fraction: float, width: int) -> str:
        """Render a fractional progress bar of the given character width."""
        full = int(fraction * width)
        remainder = (fraction * width) - full
        idx = int(remainder * (len(self.BAR_CHARS) - 1))
        bar = self.BAR_CHARS[-1] * full
        if full < width:
            bar += self.BAR_CHARS[idx]
            bar += " " * (width - full - 1)
        return bar

    def _draw(self):
        if not self.is_tty:
            # Fallback: simple line per completed epoch.
            for en in self.epoch_nums:
                if len(self.epoch_done[en]) == self.n_files:
                    self._w(f"  epoch{en:03d} done  [{self.done}/{self.total}]\n")
                    # Only print once: swap it to an impossible value.
                    self.epoch_done[en].add("__printed__")
            return

        self._move_up(self._last_lines)
        lines = 0

        # -- overall progress bar --
        frac = self.done / self.total
        elapsed = time.monotonic() - self.t0
        bar_w = min(self.width - 30, 40)
        bar = self._bar(frac, bar_w)
        pct = f"{frac * 100:5.1f}%"
        counter = f"{self.done}/{self.total}"

        self._w(f"{self.ERASE_LINE}  {self.CYAN}{self.BOLD}{pct}{self.RESET} "
                f"▐{self.GREEN}{bar}{self.RESET}▌ "
                f"{self.DIM}{counter}  {elapsed:.1f}s{self.RESET}\n")
        lines += 1

        # -- per-epoch lines --
        for en in self.epoch_nums:
            done_files = self.epoch_done[en]
            c = len(done_files)
            if c >= self.n_files:
                tag = f"{self.GREEN}✓{self.RESET}"
                detail = f"{self.DIM}all files{self.RESET}"
            else:
                tag = f"{self.YELLOW}⋯{self.RESET}"
                pending = sorted(set(_EXTRACTORS.keys()) - done_files)
                detail = f"{self.DIM}waiting: {', '.join(pending)}{self.RESET}"

            epoch_frac = c / self.n_files
            mini_bar = self._bar(epoch_frac, 10)
            self._w(f"{self.ERASE_LINE}  {tag} epoch{en:03d}  "
                    f"▐{mini_bar}▌ {c}/{self.n_files}  {detail}\n")
            lines += 1

        self._last_lines = lines


def extract_run(run_dir: str) -> dict:
    """Extract all dashboard data from a run directory.

    All (epoch × file_type) tasks are submitted into a single flat
    ThreadPoolExecutor sized to ``os.cpu_count()``.  This maximises I/O
    overlap across both epochs and file types without the memory overhead
    of forking processes.
    """
    run_dir = os.path.abspath(run_dir)
    run_id = os.path.basename(run_dir)
    epoch_dirs = sorted(glob.glob(os.path.join(run_dir, "epoch*")))

    if not epoch_dirs:
        print(f"Error: no epoch directories found in {run_dir}", file=sys.stderr)
        sys.exit(1)

    max_workers = os.cpu_count() or 4
    n_epochs = len(epoch_dirs)
    n_files = len(_EXTRACTORS)

    progress = _Progress(n_epochs, n_files, max_workers)
    epoch_nums = [int(os.path.basename(d).replace("epoch", "")) for d in epoch_dirs]
    progress.set_epochs(epoch_nums)

    # Submit every (epoch, file_type) pair into one pool.
    futures: dict = {}
    epoch_results: dict[int, dict] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for epoch_dir in epoch_dirs:
            epoch_num = int(os.path.basename(epoch_dir).replace("epoch", ""))
            for name, fn in _EXTRACTORS.items():
                fut = pool.submit(fn, epoch_dir)
                futures[fut] = (epoch_num, name)

        for fut in as_completed(futures):
            epoch_num, name = futures[fut]
            epoch_results.setdefault(epoch_num, {})[name] = fut.result()
            progress.update(epoch_num, name)

    progress.finish()

    # Assemble in epoch order, dropping a trailing incomplete epoch.
    epochs = []
    for epoch_num in sorted(epoch_results):
        epochs.append(_assemble_epoch(epoch_num, epoch_results[epoch_num]))

    # Drop the last epoch if it has no archive and no training data
    # (indicates the run was interrupted before completing that epoch).
    if len(epochs) > 1:
        last = epochs[-1]
        has_archive = last["archive"].get("num_states", 0) > 0
        has_training = last["training"] != {} and not last.get("training_skipped", True)
        if not has_archive and not has_training:
            dropped = epochs.pop()
            print(f"  Dropped incomplete epoch {dropped['epoch']} (no archive/training data)")

    return {"run_id": run_id, "epochs": epochs}


# ---------------------------------------------------------------------------
# HTML template (everything except the data blob)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TTT-Discover Training Dashboard</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
    <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/languages/python.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/jsdiff/5.2.0/diff.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        :root {
            --bg-dark: #1a1a1a; --bg-card: #2a2a2a; --bg-hover: #333;
            --text-light: #e0e0e0; --text-muted: #a0a0a0;
            --accent-primary: #3b82f6; --accent-secondary: #06b6d4;
            --accent-highlight: #f97316;
            --color-bad: #ef4444; --color-good: #22c55e; --color-neutral: #64748b;
            --border-color: #404040;
        }
        body { background: var(--bg-dark); color: var(--text-light); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; overflow-x: hidden; }
        header { background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-dark) 100%); border-bottom: 2px solid var(--border-color); padding: 2rem; position: sticky; top: 0; z-index: 100; }
        h1 { font-size: 2rem; margin-bottom: 0.5rem; }
        .header-subtitle { color: var(--text-muted); font-size: 0.95rem; }
        .container { max-width: 1600px; margin: 0 auto; padding: 2rem; }
        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }
        .summary-card { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.5rem; transition: all 0.3s ease; }
        .summary-card:hover { background: var(--bg-hover); border-color: var(--accent-primary); }
        .summary-label { color: var(--text-muted); font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.5rem; }
        .summary-value { font-size: 1.8rem; font-weight: 600; color: var(--accent-primary); font-family: 'Monaco', 'Courier New', monospace; }
        .summary-subtext { font-size: 0.8rem; color: var(--text-muted); margin-top: 0.5rem; }
        .section { margin-bottom: 3rem; }
        .section-title { font-size: 1.4rem; font-weight: 600; margin-bottom: 1.5rem; border-bottom: 2px solid var(--accent-primary); padding-bottom: 0.5rem; }
        .chart-container { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.5rem; margin-bottom: 1.5rem; position: relative; min-height: 300px; }
        .chart-title { font-size: 1rem; font-weight: 600; margin-bottom: 1rem; }
        .chart-canvas-wrapper { position: relative; height: 300px; }
        .epoch-selector-container { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.5rem; margin-bottom: 1.5rem; }
        .epoch-selector-label { font-size: 0.9rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 1rem; display: block; }
        .epoch-tabs { display: flex; gap: 0.5rem; flex-wrap: wrap; }
        .epoch-tab { padding: 0.75rem 1rem; background: var(--bg-dark); border: 1px solid var(--border-color); border-radius: 4px; color: var(--text-muted); cursor: pointer; transition: all 0.2s ease; font-family: 'Monaco', 'Courier New', monospace; font-size: 0.9rem; }
        .epoch-tab:hover { background: var(--bg-hover); border-color: var(--accent-secondary); }
        .epoch-tab.active { background: var(--accent-primary); color: white; border-color: var(--accent-primary); }
        .table-container { overflow-x: auto; background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.5rem; margin-bottom: 1.5rem; }
        table { width: 100%; border-collapse: collapse; }
        thead { background: var(--bg-hover); border-bottom: 2px solid var(--border-color); }
        th { text-align: left; padding: 0.75rem; color: var(--accent-secondary); font-weight: 600; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px; }
        td { padding: 0.75rem; border-bottom: 1px solid var(--border-color); font-family: 'Monaco', 'Courier New', monospace; font-size: 0.85rem; }
        tbody tr:hover { background: var(--bg-hover); }
        .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 1.5rem; }
        .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 1.5rem; }
        .distribution-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem; }
        .tree-canvas-wrapper { position: relative; height: 500px; }
        .tree-graph-container { display: grid; grid-template-columns: 1fr 600px; gap: 1rem; min-height: 800px; }
        .tree-graph-wrapper { position: relative; height: 800px; border: 1px solid var(--border-color); border-radius: 8px; overflow: hidden; }
        .tree-detail-panel { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; overflow-y: auto; max-height: 800px; font-size: 0.85rem; }
        .tree-detail-panel h3 { color: var(--accent-secondary); margin-bottom: 0.75rem; font-size: 1rem; }
        .tree-detail-panel .detail-row { display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid var(--border-color); }
        .tree-detail-panel .detail-label { color: var(--text-muted); }
        .tree-detail-panel .detail-value { color: var(--text-light); font-family: 'Monaco', 'Courier New', monospace; text-align: right; }
        .tree-detail-panel .detail-code { background: var(--bg-dark); border: 1px solid var(--border-color); border-radius: 4px; padding: 0.5rem; margin-top: 0.5rem; font-family: 'Monaco', 'Courier New', monospace; font-size: 0.75rem; white-space: pre; word-break: break-all; max-height: 400px; overflow: auto; color: var(--text-light); }
        .tree-detail-panel pre.detail-code { margin: 0.5rem 0 0 0; }
        .tree-detail-panel pre.detail-code code { background: transparent; padding: 0; font-size: 0.75rem; }
        .diff-toggle { display: flex; align-items: center; gap: 0.5rem; margin-top: 0.75rem; }
        .diff-toggle label { color: var(--text-muted); font-size: 0.8rem; cursor: pointer; user-select: none; }
        .diff-switch { position: relative; width: 36px; height: 20px; flex-shrink: 0; }
        .diff-switch input { opacity: 0; width: 0; height: 0; }
        .diff-switch .slider { position: absolute; top: 0; left: 0; right: 0; bottom: 0; background: var(--bg-dark); border: 1px solid var(--border-color); border-radius: 10px; cursor: pointer; transition: background 0.2s; }
        .diff-switch .slider::before { content: ''; position: absolute; height: 14px; width: 14px; left: 2px; bottom: 2px; background: var(--text-muted); border-radius: 50%; transition: transform 0.2s; }
        .diff-switch input:checked + .slider { background: var(--accent-primary); border-color: var(--accent-primary); }
        .diff-switch input:checked + .slider::before { transform: translateX(16px); background: white; }
        .diff-pre { position: relative; }
        .diff-pre .diff-bg-layer { position: absolute; top: 0; left: 0; right: 0; pointer-events: none; }
        .diff-pre .diff-bg-layer span { display: block; }
        .diff-bg-add { background: rgba(34, 197, 94, 0.1); }
        .diff-bg-del { background: rgba(239, 68, 68, 0.1); }
        .diff-pre .diff-gutter { position: absolute; top: 0; left: 0; width: 1.2em; pointer-events: none; font-family: 'Monaco', 'Courier New', monospace; font-size: 0.75rem; }
        .diff-pre .diff-gutter span { display: block; color: var(--text-muted); text-align: center; user-select: none; }
        .diff-pre code { margin-left: 1.2em; display: block; }
        .tree-detail-panel .detail-placeholder { color: var(--text-muted); text-align: center; padding: 2rem 0; }
        @media (max-width: 1024px) { .tree-graph-container { grid-template-columns: 1fr; } .tree-detail-panel { max-height: 300px; } }
        .no-data { text-align: center; padding: 2rem; color: var(--text-muted); }
        footer { text-align: center; padding: 2rem; color: var(--text-muted); font-size: 0.85rem; border-top: 1px solid var(--border-color); margin-top: 3rem; }
        @media (max-width: 768px) {
            .container { padding: 1rem; } header { padding: 1rem; } h1 { font-size: 1.5rem; }
            .summary-grid, .grid-2, .grid-3 { grid-template-columns: 1fr; }
            .epoch-tabs { flex-direction: column; } .epoch-tab { width: 100%; text-align: left; }
        }
    </style>
</head>
<body>
    <header>
        <h1>TTT-Discover Training Dashboard</h1>
        <p class="header-subtitle" id="headerSubtitle">Interactive visualization of training logs</p>
    </header>
    <div class="container">
        <!-- Summary -->
        <div class="section"><div class="summary-grid" id="summaryGrid"></div></div>

        <!-- Epoch Overview -->
        <div class="section">
            <h2 class="section-title">Epoch Overview</h2>
            <div class="grid-2">
                <div class="chart-container"><div class="chart-title">Archive Values per Epoch</div><div class="chart-canvas-wrapper"><canvas id="archiveValuesChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Archive Size Growth</div><div class="chart-canvas-wrapper"><canvas id="archiveSizeChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Correctness Rate per Epoch</div><div class="chart-canvas-wrapper"><canvas id="correctnessChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Reward Statistics per Epoch</div><div class="chart-canvas-wrapper"><canvas id="rewardStatsChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Rollout Length per Epoch (tokens)</div><div class="chart-canvas-wrapper"><canvas id="lengthStatsChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Prompt Length per Epoch (tokens)</div><div class="chart-canvas-wrapper"><canvas id="promptLengthChart"></canvas></div></div>
            </div>
        </div>

        <!-- Training Metrics -->
        <div class="section">
            <h2 class="section-title">Training Metrics</h2>
            <div class="grid-2">
                <div class="chart-container"><div class="chart-title">Training Loss</div><div class="chart-canvas-wrapper"><canvas id="lossChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">KL Divergence</div><div class="chart-canvas-wrapper"><canvas id="klChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Tokens per Second</div><div class="chart-canvas-wrapper"><canvas id="tokensPerSecChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Optimizer Step Time (seconds)</div><div class="chart-canvas-wrapper"><canvas id="optimizerTimeChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Dropped Constant Reward Groups</div><div class="chart-canvas-wrapper"><canvas id="droppedGroupsChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Training Sample Counts</div><div class="chart-canvas-wrapper"><canvas id="sampleCountsChart"></canvas></div></div>
            </div>
        </div>

        <!-- PUCT Sampler -->
        <div class="section">
            <h2 class="section-title">PUCT Sampler State</h2>
            <div class="epoch-selector-container">
                <label class="epoch-selector-label">Select Epoch for Detailed Analysis</label>
                <div class="epoch-tabs" id="puct-epoch-tabs"></div>
            </div>
            <div class="grid-2">
                <div class="chart-container"><div class="chart-title">Global T Counter Growth</div><div class="chart-canvas-wrapper"><canvas id="tCounterChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Archive Nodes Over Epochs</div><div class="chart-canvas-wrapper"><canvas id="nodesCountChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Visitation Count Distribution (n(s)) &mdash; Epoch <span id="selectedEpoch">0</span></div><div class="chart-canvas-wrapper"><canvas id="visitationDistChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Q-Value Distribution (m(s)) &mdash; Epoch <span id="selectedEpoch2">0</span></div><div class="chart-canvas-wrapper"><canvas id="qValueDistChart"></canvas></div></div>
            </div>
        </div>

        <!-- Per-Seed Rollout Analysis -->
        <div class="section">
            <h2 class="section-title">Per-Seed Rollout Analysis</h2>
            <div class="epoch-selector-container">
                <label class="epoch-selector-label">Select Epoch for Seed Details</label>
                <div class="epoch-tabs" id="seed-epoch-tabs"></div>
            </div>
            <div class="table-container">
                <table id="seedTable">
                    <thead><tr><th>Seed ID</th><th>Rollouts</th><th>Correct</th><th>Correct Rate</th><th>Reward Mean</th><th>Reward Max</th><th>Raw Score Min</th><th>Raw Score Max</th><th>Len Mean</th><th>Len Min</th><th>Len Max</th><th>Prompt Len</th></tr></thead>
                    <tbody id="seedTableBody"></tbody>
                </table>
            </div>
            <div class="grid-2">
                <div class="chart-container"><div class="chart-title">Reward Distribution &mdash; Epoch <span id="selectedEpoch3">0</span></div><div class="chart-canvas-wrapper"><canvas id="rewardDistHistChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Rollout Length Distribution &mdash; Epoch <span id="selectedEpoch3b">0</span></div><div class="chart-canvas-wrapper"><canvas id="lengthDistChart"></canvas></div></div>
            </div>
        </div>

        <!-- Archive Tree -->
        <div class="section">
            <h2 class="section-title">Archive Tree Visualization</h2>
            <div class="epoch-selector-container">
                <label class="epoch-selector-label">Select Epoch for Tree Structure</label>
                <div class="epoch-tabs" id="tree-epoch-tabs"></div>
            </div>
            <div class="distribution-grid">
                <div class="chart-container"><div class="chart-title">Node Depth Distribution &mdash; Epoch <span id="selectedEpoch4">0</span></div><div class="chart-canvas-wrapper"><canvas id="depthDistChart"></canvas></div></div>
                <div class="chart-container"><div class="chart-title">Node Value Distribution &mdash; Epoch <span id="selectedEpoch5">0</span></div><div class="chart-canvas-wrapper"><canvas id="valueDistChart"></canvas></div></div>
            </div>
            <div class="chart-container" style="min-height:830px; padding-bottom: 1rem;">
                <div class="chart-title">Tree Structure &mdash; Epoch <span id="selectedEpoch6">0</span> <span style="color:var(--text-muted); font-size:0.8rem;">(scroll to zoom, drag to pan, click node for details)</span></div>
                <div class="tree-graph-container">
                    <div class="tree-graph-wrapper" id="treeGraph"></div>
                    <div class="tree-detail-panel" id="treeDetailPanel">
                        <h3>Node Details</h3>
                        <div class="detail-placeholder">Click a node to view details</div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    <footer>Generated by nanodiscoverviz &middot; TTT-Discover Dashboard</footer>

    <script>
    // ---- embedded data (injected by generate_dashboard.py) ----
    const dashboardData = %%DATA_PLACEHOLDER%%;

    // ---- dashboard logic ----
    const charts = {};
    let currentEpochs = { puct: 0, seeds: 0, tree: 0 };

    function fmt(num, dec = 2) {
        if (num === null || num === undefined) return 'N/A';
        if (num >= 1e6) return (num / 1e6).toFixed(1) + 'M';
        if (num >= 1e3) return (num / 1e3).toFixed(1) + 'K';
        return typeof num === 'number' ? num.toFixed(dec) : num;
    }

    function valGrad(value, min, max) {
        if (min === max) return '#999';
        const n = (value - min) / (max - min);
        if (n < 0.5) {
            const r = n * 2;
            return `rgb(${Math.round(239+(34-239)*r)},${Math.round(68+(197-68)*r)},68)`;
        }
        const r = (n - 0.5) * 2;
        return `rgb(34,${Math.round(197-197*r)},${Math.round(68+(197-68)*r)})`;
    }

    // --- reusable chart options ---
    const darkScale = (label) => ({
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#e0e0e0' } } },
        scales: {
            y: { ticks: { color: '#a0a0a0' }, grid: { color: '#404040' }, title: { display: true, text: label, color: '#e0e0e0' } },
            x: { ticks: { color: '#a0a0a0' }, grid: { color: '#404040' } },
        }
    });
    const darkScaleZero = (label) => {
        const o = darkScale(label);
        o.scales.y.beginAtZero = true;
        return o;
    };

    function lineDS(label, color, data) {
        return { label, data, borderColor: color, tension: 0.3, fill: false, pointRadius: 4, pointHitRadius: 12, pointBackgroundColor: color };
    }

    function barDS(label, data, color) {
        return { label, data, backgroundColor: color, borderColor: '#e0e0e0', borderWidth: 1 };
    }

    function mk(id, type, labels, datasets, opts) {
        const key = id.replace('Chart', '');
        if (charts[key]) charts[key].destroy();
        charts[key] = new Chart(document.getElementById(id).getContext('2d'), { type, data: { labels, datasets }, options: opts });
    }

    const whiskerPlugin = {
        id: 'whiskerPlugin',
        afterDatasetsDraw(chart) {
            const meta = chart.getDatasetMeta(0);
            if (!meta || !chart.data.datasets[0]._whiskerMin) return;
            const ctx = chart.ctx, mins = chart.data.datasets[0]._whiskerMin, maxs = chart.data.datasets[0]._whiskerMax;
            const color = chart.data.datasets[0].borderColor || '#888';
            ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.globalAlpha = 0.6;
            const capW = 8;
            meta.data.forEach((pt, i) => {
                if (mins[i] == null || maxs[i] == null) return;
                const x = pt.x, yScale = chart.scales.y;
                const yMin = yScale.getPixelForValue(mins[i]), yMax = yScale.getPixelForValue(maxs[i]);
                ctx.beginPath(); ctx.moveTo(x, yMin); ctx.lineTo(x, yMax); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(x - capW, yMin); ctx.lineTo(x + capW, yMin); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(x - capW, yMax); ctx.lineTo(x + capW, yMax); ctx.stroke();
            });
            ctx.restore();
        }
    };

    function mkWhisker(id, labels, means, mins, maxs, color, label, yLabel) {
        const key = id.replace('Chart', '');
        if (charts[key]) charts[key].destroy();
        const ds = { ...lineDS(label, color, means), _whiskerMin: mins, _whiskerMax: maxs };
        const allVals = [...mins, ...maxs].filter(v => v != null);
        const yMin = allVals.length ? Math.min(...allVals) : 0;
        const yMax = allVals.length ? Math.max(...allVals) : 1;
        const pad = (yMax - yMin) * 0.1 || 1;
        const opts = darkScale(yLabel);
        opts.scales.y.min = yMin - pad;
        opts.scales.y.max = yMax + pad;
        opts.plugins = opts.plugins || {};
        opts.plugins.tooltip = {
            callbacks: {
                label: function(ctx) {
                    const i = ctx.dataIndex, d = ctx.dataset;
                    const mean = d.data[i], mn = d._whiskerMin[i], mx = d._whiskerMax[i];
                    return [
                        `Max: ${mx != null ? mx.toFixed(8) : 'N/A'}`,
                        `Mean: ${mean != null ? mean.toFixed(8) : 'N/A'}`,
                        `Min: ${mn != null ? mn.toFixed(8) : 'N/A'}`,
                    ];
                }
            }
        };
        charts[key] = new Chart(document.getElementById(id).getContext('2d'), {
            type: 'line', data: { labels, datasets: [ds] }, options: opts, plugins: [whiskerPlugin]
        });
    }

    // --- init ---
    function initSummary() {
        const D = dashboardData, last = D.epochs[D.epochs.length - 1];
        const allVals = D.epochs.flatMap(e => e.archive.values);
        const best = allVals.length ? Math.max(...allVals) : 0;
        const total = D.epochs.reduce((s, e) => s + (e.evaluation.total_rollouts || 0), 0);
        let bestEpoch = 0;
        D.epochs.forEach(e => {
            if (e.archive.values.length && Math.max(...e.archive.values) === best) bestEpoch = e.epoch;
        });
        window._bestEpochIndex = bestEpoch;

        const items = [
            { l: 'Run ID', v: D.run_id, s: '' },
            { l: 'Total Epochs', v: D.epochs.length, s: '' },
            { l: 'Total Rollouts', v: fmt(total), s: '8 seeds × 64 per seed' },
            { l: 'Best Value Achieved', v: best.toFixed(8), s: 'Epoch ' + bestEpoch + ' · Higher is better (negated minimization)' },
            { l: 'Final Archive Size', v: last.archive.num_states, s: 'of max 1000 nodes' },
            { l: 'Final Correctness Rate', v: (last.evaluation.correct_rate * 100).toFixed(1) + '%', s: last.evaluation.correct_count + ' / ' + last.evaluation.total_rollouts },
        ];
        document.getElementById('summaryGrid').innerHTML = items.map(i =>
            `<div class="summary-card"><div class="summary-label">${i.l}</div><div class="summary-value">${i.v}</div>${i.s ? `<div class="summary-subtext">${i.s}</div>` : ''}</div>`
        ).join('');
        document.getElementById('headerSubtitle').textContent = `Run: ${D.run_id} | ${D.epochs.length} epochs | ${fmt(total)} total rollouts`;
    }

    function epochLabels() { return dashboardData.epochs.map(e => `Epoch ${e.epoch}`); }

    // overview charts
    function createOverview() {
        const L = epochLabels(), E = dashboardData.epochs;
        mkWhisker('archiveValuesChart', L,
            E.map(e => e.archive.value_mean),
            E.map(e => e.archive.value_min),
            E.map(e => e.archive.value_max),
            '#3b82f6', 'Mean Value', 'Archive Value');
        // Highlight best-epoch point on archive chart
        if (charts.archiveValues) {
            const bestEp = window._bestEpochIndex;
            const bi = E.findIndex(e => e.epoch === bestEp);
            const bestMax = bi >= 0 ? E[bi].archive.value_max : null;
            if (bestMax != null) {
                const bestDS = {
                    label: 'Best Max (Epoch ' + bestEp + ')',
                    data: E.map((_, i) => i === bi ? bestMax : null),
                    borderColor: '#f97316',
                    backgroundColor: '#f97316',
                    pointRadius: E.map((_, i) => i === bi ? 8 : 0),
                    pointHitRadius: 12,
                    pointStyle: 'star',
                    showLine: false,
                    _whiskerMin: E.map(() => null),
                    _whiskerMax: E.map(() => null),
                };
                charts.archiveValues.data.datasets.push(bestDS);
                charts.archiveValues.update();
            }
        }
        mk('archiveSizeChart', 'line', L, [lineDS('Archive Nodes', '#06b6d4', E.map(e => e.archive.num_states))], { ...darkScaleZero('Number of Nodes'), scales: { ...darkScaleZero('Number of Nodes').scales, y: { ...darkScaleZero('Number of Nodes').scales.y, max: 1000 } } });
        const rates = E.map(e => e.evaluation.correct_rate * 100);
        mk('correctnessChart', 'bar', L, [{ ...barDS('Correctness Rate (%)', rates, '#22c55e'), backgroundColor: rates.map(r => r > 50 ? '#22c55e' : r > 25 ? '#f97316' : '#ef4444') }], { ...darkScaleZero('Percentage (%)'), scales: { ...darkScaleZero('Percentage (%)').scales, y: { ...darkScaleZero('Percentage (%)').scales.y, max: 100 } } });
        mkWhisker('rewardStatsChart', L,
            E.map(e => e.evaluation.reward_mean || 0),
            E.map(e => e.evaluation.reward_min || 0),
            E.map(e => e.evaluation.reward_max || 0),
            '#3b82f6', 'Mean Reward', 'Reward');
        mkWhisker('lengthStatsChart', L,
            E.map(e => e.evaluation.length_mean || 0),
            E.map(e => e.evaluation.length_min || 0),
            E.map(e => e.evaluation.length_max || 0),
            '#06b6d4', 'Mean Length', 'Tokens');
        mkWhisker('promptLengthChart', L,
            E.map(e => e.evaluation.prompt_length_mean || 0),
            E.map(e => e.evaluation.prompt_length_min || 0),
            E.map(e => e.evaluation.prompt_length_max || 0),
            '#ec4899', 'Mean Prompt', 'Tokens');
    }

    // training charts
    function createTraining() {
        const L = epochLabels(), E = dashboardData.epochs;
        mk('lossChart', 'line', L, [lineDS('Training Loss', '#f97316', E.map(e => e.training['train/loss'] || 0))], darkScale('Loss'));
        mk('klChart', 'line', L, [lineDS('KL Divergence', '#a855f7', E.map(e => e.training.kl_policy_base || 0))], darkScale('KL'));
        mk('tokensPerSecChart', 'line', L, [lineDS('Tokens/Second', '#ec4899', E.map(e => e.training['train/tokens_per_sec'] || 0))], darkScaleZero('Tokens/Sec'));
        mk('optimizerTimeChart', 'bar', L, [barDS('Optimizer Time (s)', E.map(e => e.training['train/optimizer_time_s'] || 0), '#14b8a6')], darkScaleZero('Seconds'));
        mk('droppedGroupsChart', 'bar', L, [barDS('Dropped Groups', E.map(e => e.training.dropped_constant_reward_groups || 0), '#ef4444')], darkScaleZero('Count'));
        mk('sampleCountsChart', 'bar', L, [
            barDS('Samples Used', E.map(e => e.training.num_loss_samples || 0), '#22c55e'),
            barDS('Samples Dropped (Invalid Loss)', E.map(e => e.training.dropped_invalid_loss_samples || 0), '#ef4444'),
        ], {
            ...darkScaleZero('Samples'),
            scales: {
                ...darkScaleZero('Samples').scales,
                x: { ...darkScaleZero('Samples').scales.x, stacked: true },
                y: { ...darkScaleZero('Samples').scales.y, stacked: true },
            },
        });
    }

    // PUCT charts
    function createPUCT() {
        const L = epochLabels(), E = dashboardData.epochs;
        mk('tCounterChart', 'line', L, [lineDS('Global T', '#06b6d4', E.map(e => e.sampler.puct_T || 0))], darkScaleZero('T Counter'));
        mk('nodesCountChart', 'line', L, [lineDS('Tracked Nodes', '#22c55e', E.map(e => e.sampler.num_nodes || 0))], darkScaleZero('Count'));
    }

    function updateVisitation(ei) {
        const ep = dashboardData.epochs[ei];
        const labels = Object.keys(ep.sampler.puct_n || {}).map(k => k.substring(0, 8));
        mk('visitationDistChart', 'bar', labels, [barDS('n(s)', Object.values(ep.sampler.puct_n || {}), '#3b82f6')], darkScaleZero('Count'));
    }

    function updateQValue(ei) {
        const ep = dashboardData.epochs[ei];
        const vals = Object.values(ep.sampler.puct_m || {});
        const labels = Object.keys(ep.sampler.puct_m || {}).map(k => k.substring(0, 8));
        mk('qValueDistChart', 'bar', labels, [{
            ...barDS('m(s)', vals, '#3b82f6'),
            backgroundColor: vals.map(v => valGrad(v, Math.min(...vals), Math.max(...vals)))
        }], darkScale('Value'));
    }

    function updateSeedTable(ei) {
        const seeds = dashboardData.epochs[ei].evaluation.per_seed || [];
        document.getElementById('seedTableBody').innerHTML = seeds.map(s =>
            `<tr><td>${s.seed_id}</td><td>${s.num_rollouts}</td><td>${s.correct_count}</td><td>${((s.correct_count/s.num_rollouts)*100).toFixed(1)}%</td><td>${s.reward_mean.toFixed(4)}</td><td>${s.reward_max.toFixed(4)}</td><td>${s.raw_score_min !== null ? s.raw_score_min.toFixed(4) : 'N/A'}</td><td>${s.raw_score_max !== null ? s.raw_score_max.toFixed(4) : 'N/A'}</td><td>${s.length_mean !== null ? Math.round(s.length_mean) : 'N/A'}</td><td>${s.length_min !== null ? s.length_min : 'N/A'}</td><td>${s.length_max !== null ? s.length_max : 'N/A'}</td><td>${s.prompt_length !== null ? s.prompt_length : 'N/A'}</td></tr>`
        ).join('');
    }

    function updateRewardDist(ei) {
        const dist = dashboardData.epochs[ei].evaluation.reward_distribution || {};
        mk('rewardDistHistChart', 'bar', Object.keys(dist), [barDS('Rollout Count', Object.values(dist), '#f97316')], darkScaleZero('Count'));
    }

    function updateLengthDist(ei) {
        const lengths = dashboardData.epochs[ei].evaluation.rollout_lengths || [];
        if (!lengths.length) return;
        const mn = Math.min(...lengths), mx = Math.max(...lengths);
        const B = 15, w = Math.max((mx - mn) / B, 1);
        const hist = Array(B).fill(0);
        lengths.forEach(v => { hist[Math.min(Math.floor((v - mn) / w), B - 1)]++; });
        const labels = Array(B).fill(0).map((_, i) => {
            const lo = Math.round(mn + i * w);
            return i < B - 1 ? `${lo}` : `${lo}+`;
        });
        mk('lengthDistChart', 'bar', labels, [{
            ...barDS('Rollouts', hist, '#06b6d4'),
            backgroundColor: hist.map((_, i) => {
                const r = i / B;
                return `rgba(6, 182, 212, ${0.3 + 0.7 * r})`;
            })
        }], darkScaleZero('Count'));
    }

    function updateDepthDist(ei) {
        const dist = dashboardData.epochs[ei].archive.depth_distribution || {};
        const depths = Object.keys(dist).map(Number).sort((a, b) => a - b);
        mk('depthDistChart', 'bar', depths.map(d => `Depth ${d}`), [barDS('Node Count', depths.map(d => dist[d]), '#06b6d4')], darkScaleZero('Count'));
    }

    function updateValueDist(ei) {
        const ep = dashboardData.epochs[ei], vals = ep.archive.values || [];
        if (!vals.length) return;
        const mn = ep.archive.value_min, mx = ep.archive.value_max, B = 10, w = (mx - mn) / B;
        const hist = Array(B).fill(0);
        vals.forEach(v => { hist[Math.min(Math.floor((v - mn) / w), B - 1)]++; });
        const labels = Array(B).fill(0).map((_, i) => (mn + i * w).toFixed(2));
        mk('valueDistChart', 'bar', labels, [{
            ...barDS('Node Count', hist, '#06b6d4'),
            backgroundColor: hist.map((_, i) => {
                const r = i / B;
                if (r < 0.5) { const t = r * 2; return `rgb(${Math.round(239+(34-239)*t)},${Math.round(68+(197-68)*t)},68)`; }
                const t = (r - 0.5) * 2; return `rgb(34,${Math.round(197-197*t)},${Math.round(68+(197-68)*t)})`;
            })
        }], darkScaleZero('Count'));
    }

    let treeNetwork = null;
    let treeNodeData = [];

    function drawTree(ei) {
        const ep = dashboardData.epochs[ei], nodes = ep.archive.tree_nodes || [];
        const container = document.getElementById('treeGraph');
        const panel = document.getElementById('treeDetailPanel');
        panel.innerHTML = '<h3>Node Details</h3><div class="detail-placeholder">Click a node to view details</div>';

        if (treeNetwork) { treeNetwork.destroy(); treeNetwork = null; }
        if (!nodes.length) { container.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100%;color:#a0a0a0;">No tree data</div>'; return; }

        treeNodeData = nodes;
        const mn = ep.archive.value_min, mx = ep.archive.value_max;

        // Build vis.js datasets
        const visNodes = new vis.DataSet(nodes.map(n => ({
            id: n.full_id,
            label: String(n.epoch),
            title: `${n.id}\nValue: ${n.value != null ? n.value.toFixed(8) : 'N/A'}\nDepth: ${n.depth}\nEpoch: ${n.epoch}`,
            color: { background: valGrad(n.value, mn, mx), border: '#e0e0e0', highlight: { background: '#3b82f6', border: '#ffffff' }, hover: { background: valGrad(n.value, mn, mx), border: '#3b82f6' } },
            font: { color: '#e0e0e0', size: 10, face: 'Monaco, Courier New, monospace', bold: true },
            shape: 'circle',
            size: 14,
            level: n.depth,
        })));

        const visEdges = new vis.DataSet(nodes.filter(n => n.parent_full_id).map(n => ({
            from: n.parent_full_id,
            to: n.full_id,
            color: { color: '#404040', highlight: '#3b82f6', hover: '#606060' },
            width: 1,
            arrows: { to: { enabled: true, scaleFactor: 0.5 } },
        })));

        treeNetwork = new vis.Network(container, { nodes: visNodes, edges: visEdges }, {
            layout: {
                hierarchical: {
                    direction: 'UD',
                    sortMethod: 'directed',
                    levelSeparation: 100,
                    nodeSpacing: 80,
                    treeSpacing: 120,
                    shakeTowards: 'roots',
                },
            },
            physics: false,
            interaction: {
                hover: true,
                tooltipDelay: 200,
                zoomView: true,
                dragView: true,
                navigationButtons: false,
                keyboard: { enabled: true },
            },
            nodes: { borderWidth: 1, borderWidthSelected: 3 },
            edges: { smooth: { type: 'cubicBezier', forceDirection: 'vertical', roundness: 0.4 } },
        });

        treeNetwork.on('click', function(params) {
            if (params.nodes.length > 0) {
                const nodeId = params.nodes[0];
                const node = treeNodeData.find(n => n.full_id === nodeId);
                if (node) showNodeDetail(node, mn, mx);
            } else {
                panel.innerHTML = '<h3>Node Details</h3><div class="detail-placeholder">Click a node to view details</div>';
            }
        });

        treeNetwork.on('hoverNode', function() { container.style.cursor = 'pointer'; });
        treeNetwork.on('blurNode', function() { container.style.cursor = 'default'; });
    }

    function esc(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

    // Returns {lines: string[], types: ('ctx'|'add'|'del')[]} for a unified diff view.
    // Uses jsdiff (Diff.diffLines) for production-quality diffing.
    function buildUnifiedDiff(oldText, newText) {
        const parts = Diff.diffLines(oldText, newText);
        const lines = [], types = [];
        parts.forEach(part => {
            const partLines = part.value.replace(/\n$/, '').split('\n');
            const type = part.added ? 'add' : part.removed ? 'del' : 'ctx';
            partLines.forEach(l => { lines.push(l); types.push(type); });
        });
        return { lines, types };
    }

    function showNodeDetail(node, mn, mx) {
        const panel = document.getElementById('treeDetailPanel');
        const rows = [
            ['ID', node.full_id],
            ['Short ID', node.id],
            ['Value', node.value != null ? node.value.toFixed(8) : 'N/A'],
            ['Epoch Added', node.epoch],
            ['Depth', node.depth],
            ['Parent', node.parent || '(root)'],
        ];
        if (node.parent_values && node.parent_values.length) {
            rows.push(['Parent Value(s)', node.parent_values.map(v => v.toFixed(8)).join(', ')]);
            if (node.value != null && node.parent_values.length) {
                const improvement = node.value - node.parent_values[node.parent_values.length - 1];
                const sign = improvement >= 0 ? '+' : '';
                rows.push(['Value Delta', sign + improvement.toFixed(8)]);
            }
        }
        rows.push(['Code Length', node.code_length + ' chars']);

        let html = '<h3>Node Details</h3>';
        html += rows.map(([label, value]) =>
            `<div class="detail-row"><span class="detail-label">${label}</span><span class="detail-value">${value}</span></div>`
        ).join('');

        if (node.code) {
            const parentNode = node.parent_full_id ? treeNodeData.find(n => n.full_id === node.parent_full_id) : null;
            const hasParentCode = parentNode && parentNode.code;
            if (hasParentCode) {
                html += '<div class="diff-toggle">';
                html += '<label class="diff-switch"><input type="checkbox" id="diffSwitch" checked onchange="toggleDiffOverlay(this.checked)"><span class="slider"></span></label>';
                html += '<label for="diffSwitch">Show diff vs parent</label>';
                html += '</div>';
            }
            // Always render the plain code view
            html += `<pre class="detail-code" id="codePlain" style="${hasParentCode ? 'display:none;' : ''}"><code class="language-python">${esc(node.code)}</code></pre>`;
            // If diff available, also render the unified diff view (hidden by default)
            if (hasParentCode) {
                const ud = buildUnifiedDiff(parentNode.code, node.code);
                let gutterHtml = '', bgHtml = '';
                ud.types.forEach(t => {
                    const sym = t === 'add' ? '+' : t === 'del' ? '-' : ' ';
                    const cls = t === 'add' ? ' diff-bg-add' : t === 'del' ? ' diff-bg-del' : '';
                    gutterHtml += `<span>${sym}</span>`;
                    bgHtml += `<span class="${cls}">&nbsp;</span>`;
                });
                html += `<pre class="detail-code diff-pre" id="codeDiff"><div class="diff-bg-layer" style="display:block;">${bgHtml}</div><div class="diff-gutter" style="display:block;">${gutterHtml}</div><code class="language-python">${esc(ud.lines.join('\n'))}</code></pre>`;
            }
        }
        if (node.stdout_preview) {
            html += '<div style="margin-top:0.75rem; color:var(--text-muted); font-size:0.8rem;">Stdout</div>';
            html += `<div class="detail-code">${esc(node.stdout_preview)}</div>`;
        }
        panel.innerHTML = html;
        panel.querySelectorAll('pre code.language-python').forEach(el => hljs.highlightElement(el));
        syncDiffLineHeights();
    }

    function syncDiffLineHeights() {
        const codeEl = document.querySelector('#codeDiff code');
        const gutter = document.querySelector('#codeDiff .diff-gutter');
        const bgLayer = document.querySelector('#codeDiff .diff-bg-layer');
        if (!codeEl || !gutter) return;
        const style = window.getComputedStyle(codeEl);
        const lh = parseFloat(style.lineHeight) || parseFloat(style.fontSize) * 1.5;
        gutter.querySelectorAll('span').forEach(s => { s.style.height = lh + 'px'; s.style.lineHeight = lh + 'px'; });
        bgLayer.querySelectorAll('span').forEach(s => s.style.height = lh + 'px');
    }

    window.toggleDiffOverlay = function(on) {
        const plain = document.getElementById('codePlain');
        const diff = document.getElementById('codeDiff');
        if (!plain || !diff) return;
        plain.style.display = on ? 'none' : '';
        diff.style.display = on ? '' : 'none';
    };

    function makeEpochTabs(containerId, handler) {
        const el = document.getElementById(containerId);
        el.innerHTML = dashboardData.epochs.map(e =>
            `<button class="epoch-tab ${e.epoch === 0 ? 'active' : ''}" data-epoch="${e.epoch}">Epoch ${e.epoch}</button>`
        ).join('');
        el.querySelectorAll('.epoch-tab').forEach(btn => btn.addEventListener('click', () => {
            el.querySelectorAll('.epoch-tab').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            handler(parseInt(btn.dataset.epoch));
        }));
    }

    function setEpochSpans(ids, v) { ids.forEach(id => { const el = document.getElementById(id); if (el) el.textContent = v; }); }

    document.addEventListener('DOMContentLoaded', () => {
        initSummary(); createOverview(); createTraining(); createPUCT();

        makeEpochTabs('puct-epoch-tabs', e => { setEpochSpans(['selectedEpoch', 'selectedEpoch2'], e); updateVisitation(e); updateQValue(e); });
        makeEpochTabs('seed-epoch-tabs', e => { setEpochSpans(['selectedEpoch3', 'selectedEpoch3b'], e); updateSeedTable(e); updateRewardDist(e); updateLengthDist(e); });
        makeEpochTabs('tree-epoch-tabs', e => { setEpochSpans(['selectedEpoch4', 'selectedEpoch5', 'selectedEpoch6'], e); updateDepthDist(e); updateValueDist(e); drawTree(e); });

        updateVisitation(0); updateQValue(0); updateSeedTable(0); updateRewardDist(0); updateLengthDist(0);
        updateDepthDist(0); updateValueDist(0); drawTree(0);
    });
    </script>
</body>
</html>'''


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate a self-contained HTML dashboard from a nanodiscover run folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("run_folder", help="Path to the run directory containing epoch* subdirs")
    parser.add_argument("-o", "--output", default=None, help="Output HTML path (default: <run_folder>/dashboard.html)")
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_folder)
    if not os.path.isdir(run_dir):
        print(f"Error: {run_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or os.path.join(run_dir, "dashboard.html")

    print(f"Extracting data from {run_dir} ...", file=sys.stderr)
    data = extract_run(run_dir)

    data_json = json.dumps(data)
    html = HTML_TEMPLATE.replace("%%DATA_PLACEHOLDER%%", data_json)

    with open(output_path, "w") as f:
        f.write(html)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"Dashboard written to {output_path} ({size_kb:.0f} KB)", file=sys.stderr)
    print(f"  {len(data['epochs'])} epochs, {sum(e['evaluation']['total_rollouts'] for e in data['epochs'])} total rollouts", file=sys.stderr)


if __name__ == "__main__":
    main()
