"""Choose the next adaptation action from confirmed review statistics."""

from typing import Any


def round_limit_reached(attempt: int, maximum: int) -> bool:
    """Zero explicitly means unlimited; the attempt counter is never reset."""
    return maximum > 0 and attempt >= maximum


def decide_action(
    *,
    adaptation_round: int,
    stats: dict[str, Any],
    minimum_second_round_ok: int,
    second_round_overkill_threshold: float,
    maximum_rounds: int,
    small_sample_trigger: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return the next action and reason for the current adaptation round."""
    reviewed = int(stats["tracked_review_images"])
    hard_ok = int(stats["hard_ok"])
    confirmed_ok = int(stats["confirmed_ok"])
    overkill_rate = stats["overkill_rate"]
    if adaptation_round <= 0:
        if reviewed == 0:
            return (
                "WAITING_FIRST_REVIEW",
                "no human-reviewed inference is available",
            )
        if hard_ok > 0:
            return "TRAIN_CANDIDATE", "first review contains Hard OK"
        return "CALIBRATE", "first review contains no Hard OK"
    if not round_limit_reached(adaptation_round, maximum_rounds):
        small = small_sample_trigger or {}
        if (
            small.get("enabled", False)
            and confirmed_ok >= int(small.get("min_confirmed_ok", 5))
            and overkill_rate is not None
            and overkill_rate >= float(small.get("overkill_threshold", 0.8))
        ):
            return (
                "TRAIN_CANDIDATE",
                f"concentrated overkill: confirmed OK {confirmed_ok}, overkill {overkill_rate:.2%}",
            )
        if confirmed_ok < minimum_second_round_ok:
            return (
                "WAITING_SECOND_REVIEW",
                f"confirmed OK {confirmed_ok} < {minimum_second_round_ok}",
            )
        if (
            overkill_rate is not None
            and overkill_rate > second_round_overkill_threshold
        ):
            return (
                "TRAIN_CANDIDATE",
                f"overkill {overkill_rate:.2%} > {second_round_overkill_threshold:.2%}",
            )
        return (
            "CALIBRATE",
            "second-round overkill does not require another retrain",
        )
    return "CALIBRATE", "maximum automatic adaptation rounds reached"
