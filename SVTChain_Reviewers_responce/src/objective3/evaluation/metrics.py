from __future__ import annotations

import numpy as np
import pandas as pd


def jain_fairness(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if not len(values) or np.allclose(values, 0.0):
        return 1.0
    return float(values.sum() ** 2 / (len(values) * np.sum(values**2)))


def _numeric_column(
    frame: pd.DataFrame,
    column: str,
    default: float = 0.0,
) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default)


def _boolean_column(
    frame: pd.DataFrame,
    column: str,
    default: bool,
) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype=bool)
    values = frame[column]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(default).astype(bool)
    normalized = values.astype(str).str.strip().str.casefold()
    result = normalized.map(
        {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    )
    return result.fillna(default).astype(bool)


def summarize_case(
    case: str,
    intervals: pd.DataFrame,
    sessions: pd.DataFrame,
    runtime: pd.DataFrame,
    settlement: pd.DataFrame | None = None,
    network: pd.DataFrame | None = None,
) -> dict[str, object]:
    requested = float(sessions["requested_energy_kwh"].sum())
    served = float(sessions["served_energy_kwh"].sum())
    unmet = float(sessions["unmet_energy_kwh"].sum())
    pv_available = float(intervals["pv_available_kwh"].sum())
    pv_used_col = "pv_used_kwh" if "pv_used_kwh" in intervals else "local_pv_used_kwh"
    pv_used = float(intervals[pv_used_col].sum())
    grid = float(intervals["grid_import_kwh"].sum())
    time_group = intervals.groupby("timestamp", as_index=False)["grid_import_kwh"].sum()
    slot_hours = 0.25
    if len(time_group) > 1:
        delta = pd.to_datetime(time_group["timestamp"]).sort_values().diff().dropna().dt.total_seconds().median()
        if np.isfinite(delta) and delta > 0:
            slot_hours = float(delta / 3600.0)
    service_ratios = sessions["served_energy_kwh"].to_numpy(float) / np.maximum(
        sessions["requested_energy_kwh"].to_numpy(float), 1e-12
    )
    p2p_allocation_fairness = np.nan
    if {
        "microgrid_id",
        "pretrade_deficit_kwh",
        "p2p_delivered_kwh",
    }.issubset(intervals.columns):
        allocation = intervals.groupby("microgrid_id", as_index=False).agg(
            pretrade_deficit_kwh=("pretrade_deficit_kwh", "sum"),
            p2p_delivered_kwh=("p2p_delivered_kwh", "sum"),
        )
        allocation = allocation.loc[allocation["pretrade_deficit_kwh"] > 1e-12]
        if not allocation.empty and float(allocation["p2p_delivered_kwh"].sum()) > 1e-12:
            allocation_ratios = (
                allocation["p2p_delivered_kwh"].to_numpy(float)
                / allocation["pretrade_deficit_kwh"].to_numpy(float)
            )
            p2p_allocation_fairness = jain_fairness(allocation_ratios)
    timestamps = pd.to_datetime(intervals["timestamp"])
    hours = timestamps.dt.hour.to_numpy()
    tariffs = np.where((hours >= 16) & (hours < 21), 0.28, np.where((hours >= 8) & (hours < 16), 0.18, 0.12))
    grid_cost = float(np.sum(intervals["grid_import_kwh"].to_numpy(float) * tariffs))
    screening_executed = False
    if network is not None and not network.empty:
        if "network_screening_executed" in network:
            raw_screening = network["network_screening_executed"]
            if pd.api.types.is_bool_dtype(raw_screening.dtype):
                screening_executed = bool(raw_screening.fillna(False).any())
            else:
                screening_executed = bool(
                    raw_screening.astype(str)
                    .str.strip()
                    .str.casefold()
                    .isin({"true", "1", "yes", "pass", "passed", "success"})
                    .any()
                )
        # A legacy frame without the explicit flag is not sufficient evidence
        # that the AC path actually ran, so it remains unevaluated/false.
    if network is not None and not network.empty and "network_record_type" in network:
        network_trades = network.loc[network["network_record_type"] == "trade"].copy()
        network_states = network.loc[network["network_record_type"] == "interval_state"].copy()
    else:
        network_trades = network if network is not None else pd.DataFrame()
        network_states = network if network is not None else pd.DataFrame()
    loss_kwh = float(network_trades["loss_kwh"].sum()) if not network_trades.empty else 0.0
    interval_energy_error = abs(
        pv_used + grid - float(intervals["scheduled_kwh"].sum()) - loss_kwh
    )
    pv_limit_violation = float(
        np.maximum(
            0.0,
            intervals[pv_used_col].to_numpy(float)
            - intervals["pv_available_kwh"].to_numpy(float),
        ).max(initial=0.0)
    )
    result: dict[str, object] = {
        "case": case,
        "requested_kwh": requested,
        "served_kwh": served,
        "unmet_kwh": unmet,
        "reliability": served / max(requested, 1e-12),
        "deadline_completion_rate": float(sessions["deadline_complete"].mean()),
        "pv_available_kwh": pv_available,
        "pv_used_kwh": pv_used,
        "pv_utilization": pv_used / max(pv_available, 1e-12),
        "curtailment_kwh": float(intervals["pv_curtailment_kwh"].sum()),
        "grid_import_kwh": grid,
        "peak_grid_kw": float(time_group["grid_import_kwh"].max() / slot_hours),
        "p2p_sent_kwh": float(intervals.get("p2p_sent_kwh", pd.Series(dtype=float)).sum()),
        "p2p_delivered_kwh": float(intervals.get("p2p_delivered_kwh", pd.Series(dtype=float)).sum()),
        "fairness_jain": p2p_allocation_fairness,
        "p2p_allocation_fairness_jain": p2p_allocation_fairness,
        "ev_service_fairness_jain": jain_fairness(service_ratios),
        "optimizer_runtime_mean_ms": float(runtime["optimizer_runtime_ms"].mean()),
        "optimizer_runtime_p95_ms": float(runtime["optimizer_runtime_ms"].quantile(0.95)),
        "full_loop_runtime_mean_ms": float(runtime["full_loop_runtime_ms"].mean()),
        "full_loop_runtime_p50_ms": float(runtime["full_loop_runtime_ms"].quantile(0.50)),
        "full_loop_runtime_p95_ms": float(runtime["full_loop_runtime_ms"].quantile(0.95)),
        "full_loop_runtime_max_ms": float(runtime["full_loop_runtime_ms"].max()),
        "energy_identity_error_kwh": abs(requested - served - unmet),
        "interval_energy_balance_error_kwh": interval_energy_error,
        "pv_limit_violation_kwh": pv_limit_violation,
        "grid_energy_cost": grid_cost,
        "network_screening_executed": bool(screening_executed),
    }
    if settlement is not None and not settlement.empty:
        for column in ("buyer_payment", "seller_credit", "network_charge", "settlement_residual"):
            if column in settlement:
                result[column] = float(settlement[column].sum())
        for column in ("buyer_savings_microcurrency", "seller_premium_microcurrency"):
            if column in settlement:
                result[column.removesuffix("_microcurrency")] = float(settlement[column].sum()) / 1_000_000.0
    if network is not None and not network.empty:
        network_view = network_states if not network_states.empty else network
        backoff_view = (
            network_trades
            if "network_record_type" in network
            else network
        )
        backoff_factor = _numeric_column(backoff_view, "backoff_factor", 1.0)
        proposed = _numeric_column(backoff_view, "proposed_kwh")
        approved = _numeric_column(backoff_view, "approved_sent_kwh")
        physical_residual = pd.to_numeric(
            network_view.get(
                "post_power_balance_residual_kwh",
                pd.Series(np.nan, index=network_view.index),
            ),
            errors="coerce",
        )
        physical_complete = bool(
            screening_executed
            and len(physical_residual)
            and physical_residual.notna().all()
        )
        result.update(
            {
                "min_voltage_pu": float(network_view["post_min_voltage_pu"].min()),
                "max_voltage_pu": float(network_view["post_max_voltage_pu"].max()) if "post_max_voltage_pu" in network_view else np.nan,
                "max_current_a": float(network_view["post_max_current_a"].max()),
                "base_screen_violations": int(_numeric_column(network_view, "base_voltage_violations").sum() + _numeric_column(network_view, "base_current_violations").sum()),
                "pre_screen_violations": int(_numeric_column(network_view, "pre_voltage_violations").sum() + _numeric_column(network_view, "pre_current_violations").sum()),
                "post_screen_violations": int(_numeric_column(network_view, "post_voltage_violations").sum() + _numeric_column(network_view, "post_current_violations").sum()),
                "infeasible_network_intervals": int((~_boolean_column(network_view, "network_interval_feasible", True)).sum()),
                "backoff_events": int((backoff_factor < 1.0 - 1e-12).sum()),
                "backoff_energy_kwh": float((proposed - approved).sum()),
                "i2r_loss_kwh": loss_kwh,
                "full_state_i2r_loss_kwh": float(_numeric_column(network_view, "full_state_total_i2r_loss_kwh").sum()),
                "full_state_power_balance_residual_kwh": float(
                    physical_residual.sum()
                ) if physical_complete else np.nan,
                "full_state_power_balance_residual_max_kwh": float(
                    physical_residual.max()
                ) if physical_complete else np.nan,
                "network_runtime_mean_ms": float(network_view["network_runtime_ms"].mean()),
                "network_runtime_p95_ms": float(network_view["network_runtime_ms"].quantile(0.95)),
            }
        )
    result["total_external_and_network_cost"] = grid_cost + float(result.get("network_charge", 0.0))
    reliability_gate = result["reliability"] >= 0.999999
    deadline_gate = result["deadline_completion_rate"] >= 0.999999
    physical_balance_error = float(result.get("full_state_power_balance_residual_max_kwh", np.nan))
    conservation_gate = (
        result["energy_identity_error_kwh"] <= 1e-8
        and interval_energy_error <= 1e-6
        and np.isfinite(physical_balance_error)
        and physical_balance_error <= 1e-6
    )
    pv_gate = pv_limit_violation <= 1e-8
    # An unevaluated physical-feasibility path is never a passing network gate.
    # This is particularly important for C0 and the deliberate C5 no-AC
    # ablation, whose lack of violation rows must not be read as zero
    # violations from an executed screen.
    network_gate = bool(
        screening_executed
        and result.get("post_screen_violations", 0) == 0
        and result.get("infeasible_network_intervals", 0) == 0
    )
    settlement_gate = abs(float(result.get("settlement_residual", 0.0))) <= 1e-8
    result.update(
        {
            "reliability_gate": bool(reliability_gate),
            "deadline_gate": bool(deadline_gate),
            "conservation_gate": bool(conservation_gate),
            "pv_limit_gate": bool(pv_gate),
            "network_gate": bool(network_gate),
            "settlement_gate": bool(settlement_gate),
        }
    )
    result["feasible_gate"] = bool(reliability_gate and deadline_gate and conservation_gate and pv_gate and network_gate and settlement_gate)
    return result
