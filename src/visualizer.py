from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)


def generate_all_charts(
    df: pd.DataFrame,
    stress: Dict[str, Any],
    bt_table: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # ------------------------------------------------------------------
    # Chart 1: Carry vs Negative Carry & +50bp/+100bp Margin Call Stress
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)

    labels_1a = ["Normal Carry\n(y_bond > r_RP)", "Negative Carry\n(r_RP Spike)", "Rate +50bp\n(NAV Hit)", "Rate +100bp\n(Margin Call)"]
    vals_1a = [stress["normal_carry_ret_pct"], stress["neg_carry_ret_pct"], stress["nav_hit_50_pct"], stress["nav_hit_100_pct"]]
    colors_1a = ["#009E73", "#E69F00", "#D55E00", "#C0392B"]
    bars = ax1.bar(labels_1a, vals_1a, color=colors_1a, edgecolor="black", width=0.55)
    ax1.axhline(0, color="black", linewidth=1.0)
    for b, v in zip(bars, vals_1a):
        va = "bottom" if v >= 0 else "top"
        offset = 0.35 if v >= 0 else -0.45
        ax1.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:+.2f}%", ha="center", va=va, fontweight="bold", fontsize=9.5)
    ax1.set_title("Chart 1A: Repo Fund (4x) Carry & Rate Shock NAV Impact", fontweight="bold")
    ax1.set_ylabel("Annual Carry / NAV Impact (%)")
    ax1.set_ylim(-13.0, 10.5)
    _style_ax(ax1)

    labels_1b = ["Baseline\n(400B / 300B)", "+50bp Shock\n(Effective Coll.)", "+100bp Shock\n(Margin Call)"]
    vals_1b = [133.3, 108.7, stress["effective_coll_100_pct"]]
    colors_1b = ["#34495E", "#2980B9", "#C0392B"]
    bars2 = ax2.bar(labels_1b, vals_1b, color=colors_1b, edgecolor="black", width=0.5)
    ax2.axhline(105.0, color="#C0392B", linestyle="--", linewidth=1.6, label="Margin Call Threshold (105%)")
    for b, v in zip(bars2, vals_1b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax2.set_title("Chart 1B: Collateral Maintenance Ratio & Margin Call Trigger", fontweight="bold")
    ax2.set_ylabel("Effective Collateral Ratio (%)")
    ax2.set_ylim(85, 148)
    ax2.legend(loc="upper right")
    _style_ax(ax2)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_1_rp_carry_and_margin_call_stress.png")
    plt.close()

    # ------------------------------------------------------------------
    # Chart 2: AA- Credit Herding Reversal & OTC Tail Slippage
    # ------------------------------------------------------------------
    normal_m = (df["is_crisis"] == 0) & (df["is_book_closing"] == 0)
    book_m = (df["is_book_closing"] == 1) & (df["is_crisis"] == 0)
    crisis_m = df["is_crisis"] == 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)

    regimes = ["Normal\n(Herding Compression)", "Year-End\nBook Closing", "Credit Crisis\n(Herding Reversal)"]
    spreads = [
        df.loc[normal_m, "credit_spread_bp"].mean(),
        df.loc[book_m, "credit_spread_bp"].mean(),
        df.loc[crisis_m, "credit_spread_bp"].mean(),
    ]
    bars = ax1.bar(regimes, spreads, color=["#5D6D7E", "#E67E22", "#C0392B"], edgecolor="black", width=0.5)
    for b, v in zip(bars, spreads):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f} bp", ha="center", fontweight="bold")
    ax1.set_title("Chart 2A: AA- Credit Bond Spread by Liquidity Regime", fontweight="bold")
    ax1.set_ylabel("Credit Spread over KTB 3Y (bp)")
    ax1.set_ylim(0, max(spreads) * 1.2)
    _style_ax(ax1)

    slippages = [
        df.loc[normal_m, "otc_slippage_bp"].mean(),
        df.loc[book_m, "otc_slippage_bp"].mean(),
        df.loc[crisis_m, "otc_slippage_bp"].mean(),
    ]
    bars2 = ax2.bar(regimes, slippages, color=["#2E86C1", "#F39C12", "#922B21"], edgecolor="black", width=0.5)
    for b, v in zip(bars2, slippages):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f} bp", ha="center", fontweight="bold")
    ax2.set_title("Chart 2B: OTC Bond Fire-Sale Slippage (Discount to Fair Value)", fontweight="bold")
    ax2.set_ylabel("Mean Execution Slippage (bp)")
    ax2.set_ylim(0, max(slippages) * 1.22)
    _style_ax(ax2)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_2_credit_herding_and_rollover_tail.png")
    plt.close()

    # ------------------------------------------------------------------
    # Chart 3: +15bp RP Spread Warning & Flight-to-Quality Defense
    # ------------------------------------------------------------------
    rp_alert = df["rp_spread_bp"].shift(1).fillna(0) >= 15.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)

    g1 = ["Normal\n(RP-Base < +15bp)", "Funding Stress\n(RP-Base >= +15bp)"]
    v_repo = [df.loc[~rp_alert, "ret_repo_4x_pct"].mean(), df.loc[rp_alert, "ret_repo_4x_pct"].mean()]
    v_kofr = [df.loc[~rp_alert, "ret_kofr_pct"].mean(), df.loc[rp_alert, "ret_kofr_pct"].mean()]
    x = np.arange(len(g1))
    w = 0.34
    b1 = ax1.bar(x - w / 2, v_repo, w, label="4x Private Repo Fund", color="#C0392B", edgecolor="black")
    b2 = ax1.bar(x + w / 2, v_kofr, w, label="KOFR / CD Cash Buffer", color="#009E73", edgecolor="black")
    ax1.axhline(0, color="black", linewidth=1.0)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + (0.008 if h >= 0 else -0.015), f"{h:+.3f}%", ha="center", fontweight="bold", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(g1)
    ax1.set_title("Chart 3A: RP-Base Spread (+15bp) Early Warning Signal", fontweight="bold")
    ax1.set_ylabel("Mean Daily Return (%)")
    ax1.legend(loc="lower left")
    _style_ax(ax1)

    g2 = ["AA- Credit\n(Crisis)", "KTB 10Y\n(Crisis)", "KTB 3Y FTQ\n(Crisis)", "KOFR Buffer\n(Crisis)"]
    v2 = [
        df.loc[crisis_m, "ret_credit_pct"].mean(),
        df.loc[crisis_m, "ret_ktb10_pct"].mean(),
        df.loc[crisis_m, "ret_ktb3_pct"].mean(),
        df.loc[crisis_m, "ret_kofr_pct"].mean(),
    ]
    c2 = ["#C0392B", "#E67E22", "#2980B9", "#009E73"]
    bars2 = ax2.bar(g2, v2, color=c2, edgecolor="black", width=0.52)
    ax2.axhline(0, color="black", linewidth=1.0)
    for b, v in zip(bars2, v2):
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.005 if v >= 0 else -0.012), f"{v:+.3f}%", ha="center", fontweight="bold", fontsize=9)
    ax2.set_title("Chart 3B: Flight-to-Quality Defense During Credit Stress", fontweight="bold")
    ax2.set_ylabel("Mean Daily Return (%)")
    _style_ax(ax2)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_3_quant_signals_and_ftq_defense.png")
    plt.close()

    # ------------------------------------------------------------------
    # Chart 4: 21-Year Strategy Backtest Comparison (2006 ~ 2026)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13.5, 5.5), dpi=160)
    y_pos = np.arange(len(bt_table))
    sharpes = bt_table["sharpe_ratio"].values
    colors = ["#C0392B", "#E67E22", "#8E44AD", "#5D6D7E", "#2980B9", "#009E73"]

    ax.barh(y_pos, sharpes, color=colors, edgecolor="black", height=0.58)
    ax.axvline(0, color="black", linewidth=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bt_table["strategy"].values, fontweight="bold")
    ax.invert_yaxis()

    x_max = max(1.0, sharpes.max() + 1.15)
    x_min = min(-0.6, sharpes.min() - 0.25)
    ax.set_xlim(x_min, x_max)

    for idx, row in bt_table.iterrows():
        s_val = row["sharpe_ratio"]
        txt = f"Sharpe {s_val:+.3f} | CAGR {row['cagr_pct']:+.2f}% | MDD {row['max_drawdown_pct']:.2f}%"
        x_text = max(s_val, 0.0) + 0.04
        ax.text(x_text, idx, txt, va="center", ha="left", fontweight="bold", fontsize=9.2)

    ax.set_xlabel("Annualized Sharpe Ratio (Risk-Adjusted Return, 2006-2026)", fontweight="bold")
    ax.set_title("Chart 4: Hyean RP-Hedge Quant Strategy vs Bond Alternatives (2006-2026)", fontweight="bold", fontsize=12)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_dir / "chart_4_bond_strategy_backtest_2006_2026.png")
    plt.close()
