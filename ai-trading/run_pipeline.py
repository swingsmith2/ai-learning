from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from multi_asset_eval import evaluate_symbol


@dataclass
class PipelineConfig:
    name: str
    data_dir: str
    symbols: list[str]
    fast_mode: bool
    bootstrap: int
    force_gpu: bool
    max_workers: int
    out_dir: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AI trading evaluation pipeline from config.")
    p.add_argument("--config", type=str, default="configs/daily.json", help="Path to config JSON")
    return p.parse_args()


def load_config(path: str) -> PipelineConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return PipelineConfig(
        name=raw.get("name", "run"),
        data_dir=raw["data_dir"],
        symbols=raw["symbols"],
        fast_mode=bool(raw.get("fast_mode", True)),
        bootstrap=int(raw.get("bootstrap", 50)),
        force_gpu=bool(raw.get("force_gpu", False)),
        max_workers=int(raw.get("max_workers", -1)),
        out_dir=raw.get("out_dir", "outputs/runs"),
    )


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def find_latest_run(out_root: Path) -> Path | None:
    if not out_root.exists():
        return None
    runs = [p for p in out_root.iterdir() if p.is_dir()]
    if not runs:
        return None
    return sorted(runs, key=lambda p: p.name)[-1]


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def table_markdown(df: pd.DataFrame) -> str:
    """
    Render markdown table if tabulate exists, else fallback to code block text.
    """
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```text\n" + df.to_string(index=False) + "\n```"


def build_report(df: pd.DataFrame, run_dir: Path, prev_df: pd.DataFrame | None) -> str:
    lines: list[str] = []
    lines.append(f"# Run Report: {run_dir.name}")
    lines.append("")
    lines.append("## Topline (sorted by alpha, sharpe)")
    lines.append("")

    show_cols = [
        "symbol",
        "alpha_total_return",
        "strategy_sharpe",
        "max_drawdown",
        "bootstrap_p_value",
        "wf_mean_alpha_total_return",
    ]
    safe_cols = [c for c in show_cols if c in df.columns]
    view = df[safe_cols].copy()
    lines.append(table_markdown(view))

    lines.append("")
    lines.append("## Quick Gates")
    lines.append("")
    # Simple gate heuristics
    gate = df.copy()
    gate["gate_pass"] = (
        (gate["bootstrap_p_value"] <= 0.10)
        & (gate["wf_mean_alpha_total_return"] > 0)
        & (gate["alpha_total_return"] > 0)
    )
    passed = gate[gate["gate_pass"]]
    lines.append(f"- Passed: {len(passed)}/{len(df)}")
    if len(passed):
        lines.append(table_markdown(passed[["symbol", "alpha_total_return", "strategy_sharpe"]]))

    if prev_df is not None and "symbol" in prev_df.columns:
        lines.append("")
        lines.append("## Delta vs Previous Run")
        lines.append("")
        merged = df.merge(prev_df, on="symbol", how="left", suffixes=("", "_prev"))
        merged["alpha_delta"] = merged["alpha_total_return"] - merged["alpha_total_return_prev"]
        merged["sharpe_delta"] = merged["strategy_sharpe"] - merged["strategy_sharpe_prev"]
        delta_view = merged[
            ["symbol", "alpha_total_return_prev", "alpha_total_return", "alpha_delta", "strategy_sharpe_prev", "strategy_sharpe", "sharpe_delta"]
        ].copy()
        lines.append(table_markdown(delta_view))

    lines.append("")
    lines.append("## Next-Day Signals")
    lines.append("")
    sig_cols = [
        "symbol",
        "next_prob_up",
        "next_direction",
        "next_confidence_abs",
        "next_trade_action",
        "next_trade_reason",
    ]
    sig_safe = [c for c in sig_cols if c in df.columns]
    if sig_safe:
        lines.append(table_markdown(df[sig_safe].copy()))

    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append(f"- `summary.csv`")
    lines.append(f"- `config.snapshot.json`")
    lines.append(f"- `report.md`")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out_root = Path(cfg.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / f"{utc_stamp()}-{cfg.name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot config used for this run
    (run_dir / "config.snapshot.json").write_text(
        json.dumps(cfg.__dict__, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Previous run for delta
    prev_dir = find_latest_run(out_root)
    prev_df: pd.DataFrame | None = None
    if prev_dir and prev_dir != run_dir:
        prev_csv = prev_dir / "summary.csv"
        if prev_csv.exists():
            prev_df = pd.read_csv(prev_csv)

    rows: list[dict[str, Any]] = []
    for sym in cfg.symbols:
        print(f"\n=== {sym} ===")
        row = evaluate_symbol(
            symbol=sym,
            data_dir=cfg.data_dir,
            bootstrap_n=cfg.bootstrap,
            fast_mode=cfg.fast_mode,
            force_gpu=cfg.force_gpu,
            max_workers=cfg.max_workers,
        )
        print(
            f"alpha={pct(row['alpha_total_return'])}, "
            f"sharpe={row['strategy_sharpe']:.3f}, "
            f"p={row['bootstrap_p_value']:.4f}"
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["alpha_total_return", "strategy_sharpe"], ascending=False).reset_index(drop=True)
    df.to_csv(run_dir / "summary.csv", index=False)

    report = build_report(df, run_dir=run_dir, prev_df=prev_df)
    (run_dir / "report.md").write_text(report, encoding="utf-8")

    print("\nSaved:")
    print(f"- {run_dir / 'summary.csv'}")
    print(f"- {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()

