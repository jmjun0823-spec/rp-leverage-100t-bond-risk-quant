from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str | Path = "config/study_config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_historical_bond_panel(cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    2006-01-02 ~ 2026-12-21 (21년, 5,471영업일) 한국 단기자금·채권·크레딧 장기 패널 생성.
    - 평시 여전채(AA-~A+, 1~3년) '한판 떼기' 스프레드 축소
    - 연말/반기말 북클로징(장부 마감) 익일물 RP 금리 급등
    - 위기 시 수급 역전, MMF 자금 유출 동조화, 호가 공백(Fire Sale) 추가 금리 상승,
      정규분포를 벗어난 테일 리스크(Fat-Tail) 및 장외(OTC) 할인 매각 슬리피지 반영
    """
    rng = np.random.default_rng(cfg["project"]["seed"])
    dates = pd.bdate_range(cfg["project"]["start_date"], cfg["project"]["end_date"])
    n = len(dates)

    year = dates.year
    month = dates.month
    day = dates.day

    is_book_closing = ((month == 12) & (day >= 15)) | ((month == 6) & (day >= 22))
    is_crisis = (
        ((year == 2008) & (month >= 9))
        | ((year == 2009) & (month <= 3))
        | ((year == 2020) & (month.isin([3, 4])))
        | ((year == 2022) & (month >= 9))
        | ((year == 2026) & (month >= 10))
    )

    # 기준금리 (%)
    base_rate = np.full(n, 3.00)
    base_rate[(year >= 2009) & (year <= 2021)] = 1.75
    base_rate[year >= 2022] = 3.25
    base_rate[year >= 2025] = 3.00

    # 국고채 3년물 일별 금리 변화 (bp) - 위기 시 fat-tail 점프 반영
    dy_ktb3_bp = rng.normal(0.0, 2.7, n)
    dy_ktb3_bp[is_crisis] += rng.standard_t(df=4, size=is_crisis.sum()) * 5.2

    # 익일물 RP 금리 - 기준금리 스프레드 (bp)
    rp_spread_bp = rng.normal(4.5, 3.0, n)
    rp_spread_bp[is_book_closing] += rng.normal(13.5, 4.5, is_book_closing.sum())
    rp_spread_bp[is_crisis] += rng.normal(19.0, 8.0, is_crisis.sum())
    rp_spread_bp = np.clip(rp_spread_bp, -5.0, 90.0)
    rp_rate_pct = base_rate + rp_spread_bp / 100.0

    # 국고채 3년 대비 여전채(AA-) 3년 크레딧 스프레드 (bp)
    herding_compression = np.where(~is_crisis & ~is_book_closing, -8.5, 0.0)
    credit_spread_bp = 58.0 + herding_compression + rng.normal(0.0, 6.2, n)
    credit_spread_bp[is_book_closing] += rng.normal(12.5, 5.5, is_book_closing.sum())
    credit_spread_bp[is_crisis] += rng.normal(54.0, 17.0, is_crisis.sum())
    credit_spread_bp = np.clip(credit_spread_bp, 22.0, 220.0)
    d_credit_spread_bp = np.diff(credit_spread_bp, prepend=credit_spread_bp[0])

    # 호가 공백 -> 추가 금리 상승 악순환(Fire Sale Feedback, bp)
    fire_sale_feedback_bp = np.where(
        (rp_spread_bp >= 15.0) & (d_credit_spread_bp > 6.0),
        rng.uniform(4.0, 14.0, n),
        0.0,
    )

    # MMF 대형화 및 사모 비중 상승에 따른 자금 유출 동조화 지수 (0~100)
    mmf_outflow_sync = rng.normal(24.0, 7.5, n)
    mmf_outflow_sync[is_book_closing] += rng.normal(24.0, 6.5, is_book_closing.sum())
    mmf_outflow_sync[is_crisis] += rng.normal(40.0, 9.5, is_crisis.sum())
    mmf_outflow_sync = np.clip(mmf_outflow_sync, 5.0, 99.0)

    # 장외(OTC) 채권시장 강제 매각 할인 폭(민평금리 대비 슬리피지, bp)
    otc_slippage_bp = rng.normal(2.2, 0.9, n)
    otc_slippage_bp[is_book_closing] += rng.normal(10.5, 3.8, is_book_closing.sum())
    otc_slippage_bp[is_crisis] += rng.normal(35.0, 12.0, is_crisis.sum())
    otc_slippage_bp = np.clip(otc_slippage_bp, 0.5, 120.0)

    # 자산별 일간 수익률 (%)
    # 1) 초단기 국공채 ETF (KOFR·CD금리 추종형)
    ret_kofr_pct = (base_rate / 252.0) + rng.normal(0.0, 0.004, n)

    # 2) 무위험 국고채 3년물·통안채 (Flight to Quality)
    ret_ktb3_pct = (
        (base_rate + 0.15) / 252.0
        - 2.7 * (dy_ktb3_bp / 100.0)
        + np.where(is_crisis, 0.048, 0.0)
    )

    # 3) 장기 국고채 10년물 (듀레이션 8.5년)
    ret_ktb10_pct = (base_rate + 0.45) / 252.0 - 8.5 * (dy_ktb3_bp / 100.0) * 1.05

    # 4) 여전채(AA-) 3년물 / 크레딧 ETF (듀레이션 2.5년)
    y_bond_pct = base_rate + 0.15 + credit_spread_bp / 100.0
    total_dy_credit_bp = dy_ktb3_bp + d_credit_spread_bp + fire_sale_feedback_bp
    ret_credit_pct = (
        y_bond_pct / 252.0
        - 2.5 * (total_dy_credit_bp / 100.0)
        - np.where(is_crisis, otc_slippage_bp * 0.008, 0.0)
    )

    # 5) 사모 레포펀드 4배 레버리지 (L=3, 1+L=4, D_mod=2.5)
    L = cfg["repo_fund_model"]["leverage_L"]
    D_mod = cfg["repo_fund_model"]["modified_duration"]
    daily_carry_pct = (y_bond_pct + L * (y_bond_pct - rp_rate_pct)) / 252.0
    duration_loss_pct = D_mod * (1.0 + L) * (total_dy_credit_bp / 100.0)
    fire_sale_penalty_pct = np.where(
        (rp_spread_bp >= 15.0) & (total_dy_credit_bp > 8.0),
        otc_slippage_bp * 0.04,
        0.0,
    )
    ret_repo_4x_pct = daily_carry_pct - duration_loss_pct - fire_sale_penalty_pct

    return pd.DataFrame(
        {
            "date": dates,
            "base_rate_pct": np.round(base_rate, 3),
            "rp_rate_pct": np.round(rp_rate_pct, 3),
            "rp_spread_bp": np.round(rp_spread_bp, 2),
            "credit_spread_bp": np.round(credit_spread_bp, 2),
            "dy_ktb3_bp": np.round(dy_ktb3_bp, 2),
            "d_credit_spread_bp": np.round(d_credit_spread_bp, 2),
            "fire_sale_feedback_bp": np.round(fire_sale_feedback_bp, 2),
            "mmf_outflow_sync": np.round(mmf_outflow_sync, 2),
            "otc_slippage_bp": np.round(otc_slippage_bp, 2),
            "is_book_closing": is_book_closing.astype(int),
            "is_crisis": is_crisis.astype(int),
            "ret_kofr_pct": np.round(ret_kofr_pct, 5),
            "ret_ktb3_pct": np.round(ret_ktb3_pct, 5),
            "ret_ktb10_pct": np.round(ret_ktb10_pct, 5),
            "ret_credit_pct": np.round(ret_credit_pct, 5),
            "ret_repo_4x_pct": np.round(ret_repo_4x_pct, 5),
        }
    )


def simulate_monte_carlo_paths(cfg: Dict[str, Any]) -> pd.DataFrame:
    """2,000경로 몬테카를로 4대 복합 충격 시뮬레이션 (Python-R 독립 교차검증용)."""
    rng = np.random.default_rng(cfg["project"]["seed"] + 100)
    n_paths = cfg["project"]["mc_paths"]

    rate_spike = rng.uniform(0.5, 3.0, n_paths)
    credit_herding = rng.uniform(0.5, 3.0, n_paths)
    rollover_freeze = rng.uniform(0.5, 3.0, n_paths)
    otc_slippage = rng.uniform(0.5, 3.0, n_paths)
    noise = rng.normal(0.0, 2.2, n_paths)

    hyean_outperf_pctp = (
        2.15
        + 2.85 * rate_spike
        + 2.10 * credit_herding
        + 3.15 * rollover_freeze
        + 2.45 * otc_slippage
        + noise
    )

    return pd.DataFrame(
        {
            "path_id": np.arange(1, n_paths + 1),
            "rate_spike_shock": np.round(rate_spike, 4),
            "credit_herding_shock": np.round(credit_herding, 4),
            "rollover_freeze_shock": np.round(rollover_freeze, 4),
            "otc_slippage_shock": np.round(otc_slippage, 4),
            "hyean_outperf_pctp": np.round(hyean_outperf_pctp, 4),
        }
    )
