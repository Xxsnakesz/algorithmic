"""
main.py – entry point for the XAUUSD Quantitative Trading Framework.

Usage
-----
    python main.py backtest          # full backtest
    python main.py walkforward       # walk-forward validation (with Monte Carlo)
    python main.py walkforward_mc    # alias for walkforward
    python main.py montecarlo        # Monte Carlo simulation on backtest trades
    python main.py forward           # start forward-test / paper-trading loop
    python main.py all               # backtest + walkforward + montecarlo
    python main.py finetune          # fine-tune Chronos-2 on XAUUSD data
    python main.py train_ensemble    # train XGBoost + LSTM ensemble models
    python main.py fetch_macro       # download DXY, VIX, COT macro data
"""

import argparse
import logging
import sys
from pathlib import Path

from config.config import TradingConfig
from core.backtest_engine import BacktestEngine
from core.forward_engine import ForwardEngine
from core.performance import Performance


def setup_logging(cfg: TradingConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cmd_backtest(cfg: TradingConfig) -> None:
    engine = BacktestEngine(cfg)
    trades, equity, metrics = engine.run(label="Full Backtest")
    return trades, equity, metrics


def cmd_walkforward(cfg: TradingConfig) -> None:
    engine = BacktestEngine(cfg)
    engine.walk_forward()


def cmd_montecarlo(cfg: TradingConfig, trades=None, equity=None) -> None:
    if trades is None:
        engine = BacktestEngine(cfg)
        trades, equity, _ = engine.run(label="MC-Backtest")
    perf = Performance(cfg)
    mc = perf.monte_carlo(trades, cfg.initial_capital)
    perf.print_metrics("Monte Carlo Summary", mc)


def cmd_forward(cfg: TradingConfig) -> None:
    engine = ForwardEngine(cfg)
    engine.run()


def cmd_finetune(cfg: TradingConfig) -> None:
    from core.finetune_engine import FinetuneEngine
    from core.data_engine import DataEngine

    de = DataEngine(cfg)
    df = de.load()
    ft = FinetuneEngine(cfg)
    model_path = ft.finetune(df, output_dir="output/finetuned_chronos")
    print(f"\nFine-tuned model saved to: {model_path}")
    print("To use it, set in config.py:")
    print("  use_finetuned_model = True")
    print(f'  finetuned_model_path = "{model_path}"')
    result = ft.evaluate(df, model_path)
    print("\nEvaluation:")
    for k, v in result.items():
        print(f"  {k}: {v}")


def cmd_train_ensemble(cfg: TradingConfig) -> None:
    from core.data_engine import DataEngine
    from core.feature_engine import FeatureEngine
    from core.ensemble_engine import EnsembleEngine

    de = DataEngine(cfg)
    fe = FeatureEngine(cfg)
    df = de.load()
    df = fe.compute(df)
    ensemble = EnsembleEngine(cfg)
    ensemble.train_all(df)
    print("\nEnsemble training complete.")
    print("To use ensemble, set in config.py:")
    print("  use_ensemble = True")


def cmd_fetch_macro(cfg: TradingConfig) -> None:
    from core.data_engine import DataEngine
    from core.macro_engine import MacroDataFetcher

    de = DataEngine(cfg)
    df_ohlcv = de.load()
    fetcher = MacroDataFetcher(cfg)
    merged = fetcher.fetch_and_save(df_ohlcv)
    macro_cols = [c for c in merged.columns if c.startswith(("dxy_", "vix_", "cot_"))]
    print(f"\nMacro data saved to: {cfg.macro_data_path}")
    print(f"  Date range: {merged.index.min()} -> {merged.index.max()}")
    print(f"  Rows: {len(merged)}")
    print(f"  Macro columns: {macro_cols}")
    if macro_cols:
        missing = merged[macro_cols].isna().sum()
        print(f"  Missing values:\n{missing.to_string()}")
    print("\nTo use macro filter, set in config.py:")
    print("  use_macro_filter = True")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="XAUUSD Quantitative Trading Framework (Chronos-2)"
    )
    parser.add_argument(
        "mode",
        choices=[
            "backtest", "walkforward", "walkforward_mc", "montecarlo",
            "forward", "all", "finetune", "train_ensemble", "fetch_macro",
        ],
        help="Execution mode",
    )
    args = parser.parse_args()

    cfg = TradingConfig()
    setup_logging(cfg)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    if args.mode == "backtest":
        cmd_backtest(cfg)
    elif args.mode in ("walkforward", "walkforward_mc"):
        cmd_walkforward(cfg)
    elif args.mode == "montecarlo":
        cmd_montecarlo(cfg)
    elif args.mode == "forward":
        cmd_forward(cfg)
    elif args.mode == "all":
        trades, equity, metrics = cmd_backtest(cfg)
        cmd_walkforward(cfg)
        cmd_montecarlo(cfg, trades=trades, equity=equity)
    elif args.mode == "finetune":
        cmd_finetune(cfg)
    elif args.mode == "train_ensemble":
        cmd_train_ensemble(cfg)
    elif args.mode == "fetch_macro":
        cmd_fetch_macro(cfg)


if __name__ == "__main__":
    main()
