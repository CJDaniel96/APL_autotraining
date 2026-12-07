"""Build machine-facing TRI messages from an already validated merge plan."""

import collections.abc
from typing import Any

from apl_autotraining.contracts import tri_contract


def machine_json(
    plan: collections.abc.Mapping[str, Any],
    decisions: collections.abc.Mapping[tuple[str, str], str],
    output_format: str,
) -> dict[str, Any]:
    """Serialize judged components in the selected machine JSON format."""
    # Missing judgments hold the panel at NG without synthesizing a verdict.
    overall = (
        "NG"
        if "NG" in decisions.values()
        or len(decisions) < len(plan["components"])
        else "OK"
    )
    if output_format == "type1":
        return dict(
            station_id=plan["station"],
            test_start_time=plan["timestamp"],
            ModelName=plan["product"],
            sn=plan["barcode"],
            status=overall,
            keys=[
                dict(key_name=component, box_name="", ai_result=verdict)
                for (_, component), verdict in sorted(decisions.items())
            ],
        )
    if output_format != "type2":
        raise ValueError("TRI format must be type1 or type2")

    roster = {
        tri_contract.comp_key(
            component["board"], component["component"]
        ): component
        for component in plan["components"]
    }
    boards = []
    for board, barcode in plan["identity"]["boards"].items():
        board_decisions = {
            component: verdict
            for (board_number, component), verdict in decisions.items()
            if board_number == board
        }
        if not board_decisions:
            continue
        component_count = sum(
            str(component["board"]) == board for component in plan["components"]
        )
        boards.append(
            dict(
                sn=barcode,
                status=(
                    "NG"
                    if len(board_decisions) < component_count
                    or "NG" in board_decisions.values()
                    else "OK"
                ),
                components=[
                    dict(
                        component_name=component,
                        component_status=verdict,
                        windows=[
                            dict(window_status="", window_name=name)
                            for name in roster[
                                tri_contract.comp_key(board, component)
                            ].get("window_names", [])
                        ]
                        if plan.get("window_output") == "xml_names_empty_status"
                        else [],
                    )
                    for component, verdict in sorted(board_decisions.items())
                ],
            )
        )
    return dict(
        exception="null",
        station_id=plan["station"],
        test_start_time=plan["timestamp"],
        model_name=plan["product"],
        panel_status=overall,
        boards=boards,
    )
