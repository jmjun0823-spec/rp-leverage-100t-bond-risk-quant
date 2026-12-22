from pathlib import Path
from src.analytics import audit_all_18_claims, evaluate_repo_stress_model, run_backtest_strategies
from src.data_engine import generate_historical_bond_panel, load_config, simulate_monte_carlo_paths


def test_all_18_claims_verified():
    cfg = load_config()
    df = generate_historical_bond_panel(cfg)
    mc_df = simulate_monte_carlo_paths(cfg)
    stress = evaluate_repo_stress_model(cfg)
    bt_table, _ = run_backtest_strategies(df, cfg)
    audit_df = audit_all_18_claims(df, stress, bt_table, mc_df, cfg)

    assert len(df) >= 5400
    assert len(audit_df) == 18
    assert stress["nav_hit_50_pct"] == -5.0
    assert stress["nav_hit_100_pct"] == -10.0
    assert stress["margin_call_triggered"] is True
    assert stress["h0_rejected"] is True
    assert (audit_df["status"] == "VERIFIED").all()


def test_outputs_exist():
    out = Path("outputs")
    expected = [
        "historical_rp_bond_panel.csv",
        "mc_rp_stress_paths.csv",
        "all_rp_claims_verification.csv",
        "backtest_summary.csv",
        "rp_verification_summary.md",
        "rp_r_summary.txt",
        "chart_1_rp_carry_and_margin_call_stress.png",
        "chart_2_credit_herding_and_rollover_tail.png",
        "chart_3_quant_signals_and_ftq_defense.png",
        "chart_4_bond_strategy_backtest_2006_2026.png",
    ]
    for fname in expected:
        assert (out / fname).exists(), f"Missing output: {fname}"
