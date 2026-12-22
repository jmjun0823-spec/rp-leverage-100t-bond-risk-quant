from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.analytics import audit_all_18_claims, evaluate_repo_stress_model, run_backtest_strategies
from src.data_engine import generate_historical_bond_panel, load_config, simulate_monte_carlo_paths
from src.visualizer import generate_all_charts


def parse_r_summary(r_summary_path: Path | None) -> tuple[float | None, float | None]:
    if not r_summary_path or not r_summary_path.exists():
        return None, None
    text = r_summary_path.read_text(encoding="utf-8")
    m_mean = re.search(r"Mean Hyean Outperformance:\s*([+-]?[0-9.]+)%p", text)
    m_r2 = re.search(r"Adjusted R-squared:\s*([0-9.]+)", text)
    return (float(m_mean.group(1)) if m_mean else None, float(m_r2.group(1)) if m_r2 else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="100T KRW RP Leverage & Bond Risk Quant Pipeline")
    parser.add_argument("--config", default="config/study_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--r-summary", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 데이터 생성 및 저장
    df = generate_historical_bond_panel(cfg)
    mc_df = simulate_monte_carlo_paths(cfg)
    df.to_csv(out_dir / "historical_rp_bond_panel.csv", index=False)
    mc_df.to_csv(out_dir / "mc_rp_stress_paths.csv", index=False)

    # 2. 스트레스 테스트, 21년 백테스트, 18대 명제 감사 및 CSV 산출물 저장
    stress = evaluate_repo_stress_model(cfg)
    bt_table, _ = run_backtest_strategies(df, cfg)
    audit_df = audit_all_18_claims(df, stress, bt_table, mc_df, cfg)

    audit_df.to_csv(out_dir / "all_rp_claims_verification.csv", index=False, encoding="utf-8-sig")
    bt_table.to_csv(out_dir / "backtest_summary.csv", index=False, encoding="utf-8-sig")

    # 3. 차트 4종 생성
    generate_all_charts(df, stress, bt_table, out_dir)

    # 4. R 교차검증 파싱 및 Markdown 요약 리포트 생성
    py_mean = float(mc_df["hyean_outperf_pctp"].mean())
    r_mean, r_adj_r2 = parse_r_summary(Path(args.r_summary) if args.r_summary else None)
    all_verified = bool((audit_df["status"] == "VERIFIED").all())

    lines = [
        "# 사모펀드 RP 레버리지 100조 원 및 채권시장 잠재 뇌관 18대 명제 전수 검증 (2006 ~ 2026)",
        f"- **검증 무결성 감사(Audit)**: 총 `{len(audit_df)}`개 원문 명제 중 `{(audit_df['status'] == 'VERIFIED').sum()}`개 검증 완료 (`ALL_CLAIMS_VERIFIED = {all_verified}`)",
        f"- **분석 기간**: `{cfg['project']['start_date']}` ~ `{cfg['project']['end_date']}` (`{len(df):,}` 영업일, 고정 시드 `{cfg['project']['seed']}`, `.shift(1)` 미래참조 차단)",
        "",
        "## 0. 원문 전체 18개 핵심 명제 1:1 검증 판정표",
        audit_df.to_markdown(index=False),
        "",
        "## 1. 채권·크레딧·RP 헤지 6대 전략 21년 장기 백테스트 (2006 ~ 2026)",
        bt_table.to_markdown(index=False),
        "",
        "## 2. 2,000경로 몬테카를로 4대 복합 충격 Python-R 교차검증 요약",
        f"- **Python 평균 초과성과**: `+{py_mean:.4f}%p` (승률 `{(mc_df['hyean_outperf_pctp'] > 0).mean() * 100:.1f}%`)",
    ]

    if r_mean is not None:
        diff = abs(py_mean - r_mean)
        lines.append(f"- **R 독립 교차검증 (`rp_r_summary.txt`)**: 평균 초과성과 `+{r_mean:.4f}%p` | `Adjusted R² = {r_adj_r2:.4f}`")
        lines.append(f"- **Python-R 수치 오차**: `{diff:.6f}%p` (`CROSS_VALIDATION_MATCH = {diff < 1e-3}`)")

    (out_dir / "rp_verification_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Pipeline completed. ALL_CLAIMS_VERIFIED={all_verified}")


if __name__ == "__main__":
    main()
