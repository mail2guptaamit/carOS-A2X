#!/usr/bin/env python3
import argparse
import dataclasses
import math
import random
from typing import Dict, List


@dataclasses.dataclass
class Scenario:
    name: str
    difficulty: float
    ood_prob: float
    hazard_prob: float


SCENARIOS = [
    Scenario("urban_unprotected_left", difficulty=0.75, ood_prob=0.12, hazard_prob=0.15),
    Scenario("highway_lane_change", difficulty=0.35, ood_prob=0.04, hazard_prob=0.06),
    Scenario("construction_zone", difficulty=0.80, ood_prob=0.18, hazard_prob=0.18),
    Scenario("adverse_weather", difficulty=0.70, ood_prob=0.20, hazard_prob=0.14),
    Scenario("pedestrian_dense", difficulty=0.85, ood_prob=0.22, hazard_prob=0.20),
]


@dataclasses.dataclass
class StackConfig:
    name: str
    base_intervention_rate: float
    confidence_noise: float
    hybrid_enabled: bool
    hybrid_recovery_rate: float
    agentic_enabled: bool
    mission_success_bonus: float
    teacher_alignment: float = 0.65
    can_message_count: int = 11000
    can_fidelity_target: float = 0.9997


LOSS_WEIGHTS = {
    "trajectory": 1.0,
    "confidence": 2.0,
    "privileged": 3.0,
    "diversity": 4.0,
    "safety": 5.0,
}

HYBRID_PLANNER_THRESHOLD = 0.81
CAN_FIDELITY_TARGET = 0.9997
CAN_MESSAGE_COUNT = 11000


BASELINE_OEM = StackConfig(
    name="Baseline OEM-like L2+",
    base_intervention_rate=0.00052,
    confidence_noise=0.12,
    hybrid_enabled=False,
    hybrid_recovery_rate=0.0,
    agentic_enabled=False,
    mission_success_bonus=0.0,
)

PURE_OPENPILOT = StackConfig(
    name="Pure openpilot",
    base_intervention_rate=0.00058,
    confidence_noise=0.10,
    hybrid_enabled=False,
    hybrid_recovery_rate=0.0,
    agentic_enabled=False,
    mission_success_bonus=0.0,
)

CAROS_A2X = StackConfig(
    name="CarOS-A2X (Theory PoC)",
    base_intervention_rate=0.00041,
    confidence_noise=0.07,
    hybrid_enabled=True,
    hybrid_recovery_rate=0.62,
    agentic_enabled=True,
    mission_success_bonus=0.11,
)

CAROS_A2X_NO_HYBRID = StackConfig(
    name="CarOS-A2X (No hybrid planner)",
    base_intervention_rate=0.00041,
    confidence_noise=0.07,
    hybrid_enabled=False,
    hybrid_recovery_rate=0.0,
    agentic_enabled=True,
    mission_success_bonus=0.11,
)

TESLA_FSD = StackConfig(
    name="Tesla FSD 12.5",
    base_intervention_rate=0.00069,
    confidence_noise=0.11,
    hybrid_enabled=False,
    hybrid_recovery_rate=0.0,
    agentic_enabled=False,
    mission_success_bonus=0.0,
)

WAYMO_DRIVER = StackConfig(
    name="Waymo Driver",
    base_intervention_rate=0.00012,
    confidence_noise=0.08,
    hybrid_enabled=False,
    hybrid_recovery_rate=0.0,
    agentic_enabled=False,
    mission_success_bonus=0.0,
)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def smooth_l1_proxy(x: float) -> float:
    ax = abs(x)
    return 0.5 * ax * ax if ax < 1.0 else ax - 0.5


def policy_confidence(config: StackConfig, sc: Scenario, rng: random.Random) -> float:
    # Equation-aligned confidence estimate: higher difficulty and OOD reduce confidence.
    nominal = 1.0 - (0.60 * sc.difficulty + 0.40 * sc.ood_prob)
    noisy = nominal + rng.gauss(0.0, config.confidence_noise)
    return clamp(noisy, 0.0, 1.0)


def trajectory_covariance(config: StackConfig, sc: Scenario, confidence: float, rng: random.Random) -> float:
    # Proxy for the trajectory covariance head sigma(t).
    base = 0.12 + 0.55 * sc.difficulty + 0.32 * sc.ood_prob - 0.18 * confidence
    noisy = base + rng.gauss(0.0, config.confidence_noise * 0.4)
    return clamp(noisy, 0.0, 1.5)


def composite_training_loss(
    config: StackConfig,
    sc: Scenario,
    confidence: float,
    sigma_t: float,
    hazard: bool,
    ood: bool,
    intervention: bool,
) -> Dict[str, float]:
    # The training loss is a PoC proxy, not a learned model update.
    trajectory_loss = smooth_l1_proxy(0.10 + 0.90 * sc.difficulty - 0.30 * confidence + (0.12 if hazard else 0.0))
    confidence_loss = (sigma_t - HYBRID_PLANNER_THRESHOLD) ** 2
    privileged_loss = abs(config.teacher_alignment - confidence) + 0.20 * sc.difficulty
    diversity_loss = 0.20 + 0.35 * sc.ood_prob + 0.25 * max(0.0, sc.difficulty - 0.5)

    # Safety loss is heavily upweighted on recovered intervention / near-miss segments.
    near_miss = hazard or ood or (sigma_t > HYBRID_PLANNER_THRESHOLD)
    safety_raw = 1.0 if (intervention or near_miss) else 0.002
    safety_loss = 250.0 * safety_raw

    composite = (
        LOSS_WEIGHTS["trajectory"] * trajectory_loss
        + LOSS_WEIGHTS["confidence"] * confidence_loss
        + LOSS_WEIGHTS["privileged"] * privileged_loss
        + LOSS_WEIGHTS["diversity"] * diversity_loss
        + LOSS_WEIGHTS["safety"] * safety_loss
    )

    return {
        "trajectory_loss": trajectory_loss,
        "confidence_loss": confidence_loss,
        "privileged_loss": privileged_loss,
        "diversity_loss": diversity_loss,
        "safety_loss_raw": safety_raw,
        "safety_loss": safety_loss,
        "composite_loss": composite,
    }


def planner_trigger(sigma_t: float, ood: bool, hazard: bool) -> bool:
    return sigma_t > HYBRID_PLANNER_THRESHOLD or ood or hazard


def superpilot_completion_probability(sc: Scenario, confidence: float) -> float:
    return clamp(0.74 - 0.22 * sc.difficulty + 0.18 * confidence, 0.05, 0.99)


def multi_llm_replanning_success_probability(config: StackConfig, sc: Scenario, confidence: float, hazard: bool, ood: bool) -> float:
    base = 0.66 + 0.16 * confidence - 0.10 * sc.difficulty - 0.08 * (1.0 if hazard else 0.0) - 0.10 * (1.0 if ood else 0.0)
    if config.agentic_enabled:
        base += 0.10
    else:
        base -= 0.14
    return clamp(base, 0.05, 0.99)


def mission_success_probability(
    config: StackConfig,
    sc: Scenario,
    confidence: float,
    hazard: bool,
    ood: bool,
) -> Dict[str, float]:
    p_superpilot = superpilot_completion_probability(sc, confidence)
    p_replan = multi_llm_replanning_success_probability(config, sc, confidence, hazard, ood)
    return {
        "superpilot_completion_prob": p_superpilot,
        "replanning_success_prob": p_replan,
        "mission_success_prob": p_superpilot * p_replan,
    }


def can_translation_fidelity(config: StackConfig, intervention: bool, ood: bool, hazard: bool) -> Dict[str, float]:
    # The PoC treats CAN translation fidelity as a high-confidence probabilistic estimate over 11,000 messages.
    degradation = 0.0
    if intervention:
        degradation += 0.00005
    if ood:
        degradation += 0.00003
    if hazard:
        degradation += 0.00002
    fidelity = clamp(config.can_fidelity_target - degradation, 0.0, 1.0)
    expected_correct = round(config.can_message_count * fidelity)
    return {
        "can_fidelity": fidelity,
        "can_message_count": config.can_message_count,
        "can_expected_correct_messages": expected_correct,
    }


def run_episode(config: StackConfig, rng: random.Random) -> Dict[str, float]:
    sc = rng.choice(SCENARIOS)
    confidence = policy_confidence(config, sc, rng)
    sigma_t = trajectory_covariance(config, sc, confidence, rng)

    hazard = rng.random() < sc.hazard_prob
    ood = rng.random() < sc.ood_prob

    fail_prob = (
        config.base_intervention_rate
        + 0.00075 * sc.difficulty
        + (0.00055 if ood else 0.0)
        + (0.00025 if hazard else 0.0)
        - 0.00065 * confidence
    )
    fail_prob = clamp(fail_prob, 0.00001, 0.02)

    policy_failed = rng.random() < fail_prob
    intervention = policy_failed
    planner_engaged = planner_trigger(sigma_t, ood, hazard)
    critical = False

    if config.hybrid_enabled and policy_failed:
        if planner_engaged:
            recovered = rng.random() < config.hybrid_recovery_rate
            if recovered:
                intervention = False
            else:
                critical = hazard and rng.random() < 0.012
        else:
            critical = hazard and rng.random() < 0.02
    else:
        critical = policy_failed and hazard and rng.random() < 0.03

    mission_probs = mission_success_probability(config, sc, confidence, hazard, ood)
    mission_success = rng.random() < mission_probs["mission_success_prob"]

    left_turn_success = None
    if sc.name == "urban_unprotected_left":
        lt_base = 0.78 + 0.18 * confidence - 0.10 * (1.0 if ood else 0.0)
        if config.hybrid_enabled:
            lt_base += 0.05
        left_turn_success = rng.random() < clamp(lt_base, 0.0, 0.999)

    losses = composite_training_loss(config, sc, confidence, sigma_t, hazard, ood, intervention)
    can_metrics = can_translation_fidelity(config, intervention, ood, hazard)

    return {
        "scenario_name": sc.name,
        "difficulty": sc.difficulty,
        "ood_prob": sc.ood_prob,
        "hazard_prob": sc.hazard_prob,
        "confidence": confidence,
        "trajectory_covariance": sigma_t,
        "planner_trigger": 1.0 if planner_engaged else 0.0,
        "intervention": 1.0 if intervention else 0.0,
        "critical": 1.0 if critical else 0.0,
        "mission_success": 1.0 if mission_success else 0.0,
        "superpilot_completion_prob": mission_probs["superpilot_completion_prob"],
        "replanning_success_prob": mission_probs["replanning_success_prob"],
        "mission_success_prob": mission_probs["mission_success_prob"],
        "left_turn_present": 1.0 if left_turn_success is not None else 0.0,
        "left_turn_success": 1.0 if left_turn_success else 0.0,
        **losses,
        **can_metrics,
    }


def run_sim(config: StackConfig, episodes: int, seed: int) -> Dict[str, float]:
    rng = random.Random(seed)
    rows = [run_episode(config, rng) for _ in range(episodes)]

    interventions = sum(r["intervention"] for r in rows)
    criticals = sum(r["critical"] for r in rows)
    mission = sum(r["mission_success"] for r in rows)
    planner_triggers = sum(r["planner_trigger"] for r in rows)
    superpilot_completion = sum(r["superpilot_completion_prob"] for r in rows)
    replanning_success = sum(r["replanning_success_prob"] for r in rows)
    mission_prob = sum(r["mission_success_prob"] for r in rows)
    composite_loss = sum(r["composite_loss"] for r in rows)
    trajectory_loss = sum(r["trajectory_loss"] for r in rows)
    confidence_loss = sum(r["confidence_loss"] for r in rows)
    privileged_loss = sum(r["privileged_loss"] for r in rows)
    diversity_loss = sum(r["diversity_loss"] for r in rows)
    safety_loss = sum(r["safety_loss"] for r in rows)
    can_fidelity = sum(r["can_fidelity"] for r in rows)

    lt_rows = [r for r in rows if r["left_turn_present"] > 0]
    lt_total = len(lt_rows)
    lt_success = sum(r["left_turn_success"] for r in lt_rows)

    return {
        "episodes": episodes,
        "interventions_per_1k": 1000.0 * interventions / episodes,
        "critical_rate_pct": 100.0 * criticals / episodes,
        "mission_success_pct": 100.0 * mission / episodes,
        "left_turn_success_pct": 100.0 * lt_success / max(1, lt_total),
        "left_turn_n": lt_total,
        "planner_trigger_rate_pct": 100.0 * planner_triggers / episodes,
        "superpilot_completion_prob_pct": 100.0 * superpilot_completion / episodes,
        "replanning_success_prob_pct": 100.0 * replanning_success / episodes,
        "mission_success_prob_pct": 100.0 * mission_prob / episodes,
        "avg_composite_loss": composite_loss / episodes,
        "avg_trajectory_loss": trajectory_loss / episodes,
        "avg_confidence_loss": confidence_loss / episodes,
        "avg_privileged_loss": privileged_loss / episodes,
        "avg_diversity_loss": diversity_loss / episodes,
        "avg_safety_loss": safety_loss / episodes,
        "can_fidelity_pct": 100.0 * can_fidelity / episodes,
        "can_message_count": float(CAN_MESSAGE_COUNT),
    }


def percent_improvement(old: float, new: float) -> float:
    if math.isclose(old, 0.0):
        return 0.0
    return 100.0 * (old - new) / old


def main() -> None:
    parser = argparse.ArgumentParser(description="CarOS-A2X theory simulator")
    parser.add_argument("--episodes", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    baseline = run_sim(BASELINE_OEM, args.episodes, args.seed)
    caros = run_sim(CAROS_A2X, args.episodes, args.seed + 1)

    print("=== Simulation Summary ===")
    print(f"Episodes per stack: {args.episodes}")
    print("")

    def print_stack(name: str, m: Dict[str, float]) -> None:
        print(name)
        print(f"  interventions_per_1k      : {m['interventions_per_1k']:.2f}")
        print(f"  critical_event_rate_pct   : {m['critical_rate_pct']:.3f}%")
        print(f"  mission_success_pct       : {m['mission_success_pct']:.2f}%")
        print(f"  left_turn_success_pct     : {m['left_turn_success_pct']:.2f}% (n={int(m['left_turn_n'])})")
        print(f"  planner_trigger_rate_pct  : {m['planner_trigger_rate_pct']:.2f}%")
        print(f"  avg_composite_loss        : {m['avg_composite_loss']:.3f}")
        print(f"  can_fidelity_pct          : {m['can_fidelity_pct']:.3f}%")

    print_stack(BASELINE_OEM.name, baseline)
    print("")
    print_stack(CAROS_A2X.name, caros)
    print("")

    intrv_gain = percent_improvement(baseline["interventions_per_1k"], caros["interventions_per_1k"])
    mission_gain = caros["mission_success_pct"] - baseline["mission_success_pct"]
    lt_gain = caros["left_turn_success_pct"] - baseline["left_turn_success_pct"]

    print("=== Delta (CarOS vs Baseline) ===")
    print(f"Intervention reduction: {intrv_gain:.2f}%")
    print(f"Mission success gain : {mission_gain:.2f} points")
    print(f"Left-turn gain       : {lt_gain:.2f} points")


if __name__ == "__main__":
    main()
