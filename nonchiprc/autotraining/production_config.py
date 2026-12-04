"""Load the user-facing production configuration shared by training/calibration."""

# 讀取及驗證 JSON

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from final_policy import validate_final_policy

BACKEND_ALIASES = {
    "bicov": "bicov_v2_3",
    "bicovad": "bicov_v2_3",
    "bicov_v2_3": "bicov_v2_3",
    "subspacead": "subspacead",
    "patchcore": "patchcore",
}
EXECUTABLE_TRAINING_BACKENDS = {"bicov_v2_3", "subspacead", "patchcore"}


def canonical_backend(value: object) -> str:
    name = str(value or "").strip().lower()
    try:
        return BACKEND_ALIASES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported detector backend: {value!r}") from exc


def single_component_backend_override(
    value: object, components: list[str] | None
) -> str | None:
    """Resolve an explicit backend override with a one-component safety guard."""

    text = str(value or "").strip()
    if not text:
        return None
    selected = [
        str(component).strip()
        for component in components or []
        if str(component).strip()
    ]
    if len(selected) != 1:
        raise ValueError("--backend override requires exactly one --component")
    return canonical_backend(text)


def _resolve_path(config_path: Path, value: object, field: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"production config path is missing: {field}")
    path = Path(text)
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


@dataclass(frozen=True)
class ProductionConfig:
    config_path: Path
    raw: dict[str, Any]
    product: str
    train_root: Path
    production_input_root: Path
    normalized_input_root: Path
    ingestion_quarantine_root: Path
    product_runs_root: Path
    review_root: Path
    review_queue_root: Path
    model_root: Path
    calibration_root: Path
    inference_history_root: Path
    backbone: Path
    default_backend: str
    component_overrides: dict[str, str]
    capture_channels: dict[str, tuple[str, ...]]

    @property
    def registry_path(self) -> Path:
        return self.model_root / "model_registry.json"

    @property
    def threshold(self) -> dict[str, Any]:
        value = self.raw.get("threshold") or {}
        if not isinstance(value, dict):
            raise TypeError("threshold must be a JSON object")
        return value

    @property
    def review_sampling(self) -> dict[str, Any]:
        value = self.raw.get("review_sampling") or {}
        if not isinstance(value, dict):
            raise TypeError("review_sampling must be a JSON object")
        return value

    @property
    def lifecycle(self) -> dict[str, Any]:
        value = self.raw.get("lifecycle") or {}
        if not isinstance(value, dict):
            raise TypeError("lifecycle must be a JSON object")
        return value

    @property
    def model_promotion(self) -> dict[str, Any]:
        value = self.raw.get("model_promotion") or {}
        if not isinstance(value, dict):
            raise TypeError("model_promotion must be a JSON object")
        return value

    @property
    def retraining(self) -> dict[str, Any]:
        value = self.raw.get("retraining") or {}
        if not isinstance(value, dict):
            raise TypeError("retraining must be a JSON object")
        return {
            "enabled": value.get("enabled", True),
            "hard_ok_train_ratio": value.get("hard_ok_train_ratio", 0.8),
            "split_seed": value.get("split_seed", 42),
            "second_round_min_confirmed_ok": value.get(
                "second_round_min_confirmed_ok", 10
            ),
            "second_round_overkill_threshold": value.get(
                "second_round_overkill_threshold", 0.30
            ),
            "max_adaptation_rounds": value.get("max_adaptation_rounds", 2),
            "gate_scope": value.get("gate_scope", "cumulative"),
            "small_sample_trigger": value.get(
                "small_sample_trigger", {"enabled": False}
            ),
        }

    @property
    def ingestion(self) -> dict[str, Any]:
        value = self.raw.get("ingestion") or {}
        if not isinstance(value, dict):
            raise TypeError("ingestion must be a JSON object")
        return value

    @property
    def training_import(self) -> dict[str, Any]:
        value = self.raw.get("training_import") or {}
        if not isinstance(value, dict):
            raise TypeError("training_import must be a JSON object")
        return value

    @property
    def storage(self) -> dict[str, bool]:
        """Return backward-compatible output retention settings.

        Configurations created before the storage policy existed keep the legacy
        full-output behavior.  Production configurations can opt into the compact
        profile by setting both values to false.
        """

        value = self.raw.get("storage")
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise TypeError("storage must be a JSON object")
        defaults = {
            "save_inference_visuals": True,
            "keep_training_artifacts": True,
        }
        result: dict[str, bool] = {}
        for key, default in defaults.items():
            configured = value.get(key, default)
            if not isinstance(configured, bool):
                raise TypeError(f"storage.{key} must be true or false")
            result[key] = configured
        return result

    def backend_for(self, component: str) -> str:
        key = component.casefold()
        if key in self.component_overrides:
            return self.component_overrides[key]
        physical_component = key.rsplit("__", 1)[0] if "__" in key else key
        return self.component_overrides.get(
            physical_component, self.default_backend
        )

    def channels_for(self, product: str) -> tuple[str, ...]:
        """Return selected capture channels; unspecified products remain single-model."""

        return self.capture_channels.get(
            product.casefold(), self.capture_channels.get("*", ("mixed",))
        )


def load_production_config(path: Path) -> ProductionConfig:
    config_path = path.resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("production config must be a JSON object")
    validate_final_policy(raw)
    from standalone_mode import disable_autofinetune

    disable_autofinetune(raw)
    product = str(raw.get("product") or "").strip()
    if not product:
        raise ValueError("production config requires a non-empty product")
    paths = raw.get("paths") or {}
    if not isinstance(paths, dict):
        raise TypeError("paths must be a JSON object")
    training = raw.get("training") or {}
    if not isinstance(training, dict):
        raise TypeError("training must be a JSON object")
    default_backend = canonical_backend(
        training.get("default_backend", "bicov_v2_3")
    )
    initial_threshold_split = training.get("initial_threshold_split", 8)
    if isinstance(initial_threshold_split, bool) or not isinstance(
        initial_threshold_split, int
    ):
        raise TypeError("training.initial_threshold_split must be an integer")
    if initial_threshold_split < 2:
        raise ValueError("training.initial_threshold_split must be at least 2")
    raw_overrides = training.get("component_overrides") or {}
    if not isinstance(raw_overrides, dict):
        raise TypeError("training.component_overrides must be a JSON object")
    overrides: dict[str, str] = {}
    for component, value in raw_overrides.items():
        backend_value = (
            value.get("backend") if isinstance(value, dict) else value
        )
        component_name = str(component).strip()
        if not component_name:
            raise ValueError(
                "component override contains an empty component name"
            )
        overrides[component_name.casefold()] = canonical_backend(backend_value)

    raw_channels = raw.get("capture_channels") or {}
    if not isinstance(raw_channels, dict):
        raise TypeError("capture_channels must be a JSON object")
    capture_channels: dict[str, tuple[str, ...]] = {}
    for product_name, values in raw_channels.items():
        product_key = str(product_name).strip().casefold()
        if not product_key:
            raise ValueError("capture_channels contains an empty product name")
        if not isinstance(values, list) or not values:
            raise TypeError(
                f"capture_channels.{product_name} must be a non-empty array of strings"
            )
        normalized: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise TypeError(
                    f"capture_channels.{product_name} must contain non-empty strings"
                )
            channel = value.strip().casefold()
            if channel not in normalized:
                normalized.append(channel)
        if "mixed" in normalized and len(normalized) != 1:
            raise ValueError(
                f"capture_channels.{product_name}: mixed cannot be combined with other channels"
            )
        capture_channels[product_key] = tuple(normalized)

    review_root = _resolve_path(
        config_path, paths.get("review_root"), "review_root"
    )
    review_queue_value = paths.get("review_queue_root")
    review_queue_root = (
        _resolve_path(config_path, review_queue_value, "review_queue_root")
        if str(review_queue_value or "").strip()
        else review_root.parent / "review_queue"
    )
    history_value = paths.get("inference_history_root")
    inference_history_root = (
        _resolve_path(config_path, history_value, "inference_history_root")
        if str(history_value or "").strip()
        else review_root.parent / "inference_history"
    )
    production_input_value = paths.get("production_input_root")
    production_input_root = (
        _resolve_path(
            config_path, production_input_value, "production_input_root"
        )
        if str(production_input_value or "").strip()
        else review_root.parent / "production_input"
    )
    normalized_input_value = paths.get("normalized_input_root")
    normalized_input_root = (
        _resolve_path(
            config_path, normalized_input_value, "normalized_input_root"
        )
        if str(normalized_input_value or "").strip()
        else review_root.parent / "normalized_input"
    )
    quarantine_value = paths.get("ingestion_quarantine_root")
    ingestion_quarantine_root = (
        _resolve_path(
            config_path, quarantine_value, "ingestion_quarantine_root"
        )
        if str(quarantine_value or "").strip()
        else review_root.parent / "ingestion_quarantine"
    )
    product_runs_value = paths.get("product_runs_root")
    product_runs_root = (
        _resolve_path(config_path, product_runs_value, "product_runs_root")
        if str(product_runs_value or "").strip()
        else review_root.parent / "product_runs"
    )

    ingestion = raw.get("ingestion") or {}
    if not isinstance(ingestion, dict):
        raise TypeError("ingestion must be a JSON object")
    enabled = ingestion.get("enabled", False)
    if not isinstance(enabled, bool):
        raise TypeError("ingestion.enabled must be true or false")
    mode = str(ingestion.get("mode", "auto")).strip().lower()
    if mode not in {
        "auto",
        "already_normalized",
        "xml_panel",
        "filename_panel",
    }:
        raise ValueError(f"unsupported ingestion.mode: {mode!r}")
    action = str(ingestion.get("file_action", "copy")).strip().lower()
    if action not in {"copy", "hardlink"}:
        raise ValueError("ingestion.file_action must be copy or hardlink")
    unresolved = (
        str(ingestion.get("unresolved_action", "quarantine")).strip().lower()
    )
    if unresolved not in {"quarantine", "error"}:
        raise ValueError(
            "ingestion.unresolved_action must be quarantine or error"
        )
    cad_validation = (
        str(ingestion.get("cad_validation", "optional")).strip().lower()
    )
    if cad_validation not in {"off", "optional", "required"}:
        raise ValueError(
            "ingestion.cad_validation must be off, optional or required"
        )
    patterns = ingestion.get("filename_patterns") or []
    if not isinstance(patterns, list) or any(
        not isinstance(item, str) for item in patterns
    ):
        raise TypeError(
            "ingestion.filename_patterns must be an array of strings"
        )
    for pattern in patterns:
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(
                f"invalid ingestion filename regex {pattern!r}: {exc}"
            ) from exc
        groups = compiled.groupindex
        if "component" not in groups and not {"base", "board_index"}.issubset(
            groups
        ):
            raise ValueError(
                "each ingestion filename regex needs group 'component' or both "
                "'base' and 'board_index'"
            )
    layouts = ingestion.get("accepted_layouts") or []
    supported_layouts = {
        "product/date/component",
        "date/product/component",
        "product/date/panel",
        "date/product/panel",
    }
    if not isinstance(layouts, list) or any(
        not isinstance(item, str) for item in layouts
    ):
        raise TypeError(
            "ingestion.accepted_layouts must be an array of strings"
        )
    unsupported_layouts = sorted(set(layouts) - supported_layouts)
    if unsupported_layouts:
        raise ValueError(
            f"unsupported ingestion.accepted_layouts: {unsupported_layouts}"
        )
    priority = ingestion.get("metadata_priority") or [
        "xml",
        "folder",
        "filename",
    ]
    if (
        not isinstance(priority, list)
        or any(item not in {"xml", "folder", "filename"} for item in priority)
        or len(set(priority)) != len(priority)
    ):
        raise ValueError(
            "ingestion.metadata_priority must contain unique xml/folder/filename values"
        )
    cad_files = ingestion.get("cad_files") or []
    if not isinstance(cad_files, list) or any(
        not isinstance(item, str) for item in cad_files
    ):
        raise TypeError("ingestion.cad_files must be an array of paths")

    training_import = raw.get("training_import") or {}
    if not isinstance(training_import, dict):
        raise TypeError("training_import must be a JSON object")
    for field in (
        "assume_input_is_ok",
        "xml_unlisted_images_are_ok",
        "require_xml_for_every_panel",
        "require_cad",
    ):
        value = training_import.get(field, False)
        if not isinstance(value, bool):
            raise TypeError(f"training_import.{field} must be true or false")
    product_name_source = (
        str(training_import.get("product_name_source", "folder"))
        .strip()
        .lower()
    )
    if product_name_source not in {"folder", "cad"}:
        raise ValueError(
            "training_import.product_name_source must be folder or cad"
        )

    retraining = raw.get("retraining") or {}
    if not isinstance(retraining, dict):
        raise TypeError("retraining must be a JSON object")
    retraining_enabled = retraining.get("enabled", True)
    if not isinstance(retraining_enabled, bool):
        raise TypeError("retraining.enabled must be true or false")
    hard_ok_train_ratio = retraining.get("hard_ok_train_ratio", 0.8)
    if isinstance(hard_ok_train_ratio, bool) or not isinstance(
        hard_ok_train_ratio, (int, float)
    ):
        raise TypeError("retraining.hard_ok_train_ratio must be a number")
    if not 0.0 < float(hard_ok_train_ratio) < 1.0:
        raise ValueError(
            "retraining.hard_ok_train_ratio must be between 0 and 1"
        )
    split_seed = retraining.get("split_seed", 42)
    if isinstance(split_seed, bool) or not isinstance(split_seed, int):
        raise TypeError("retraining.split_seed must be an integer")
    minimum_ok = retraining.get("second_round_min_confirmed_ok", 10)
    if isinstance(minimum_ok, bool) or not isinstance(minimum_ok, int):
        raise TypeError(
            "retraining.second_round_min_confirmed_ok must be an integer"
        )
    if minimum_ok < 1:
        raise ValueError(
            "retraining.second_round_min_confirmed_ok must be at least 1"
        )
    overkill_threshold = retraining.get("second_round_overkill_threshold", 0.30)
    if isinstance(overkill_threshold, bool) or not isinstance(
        overkill_threshold, (int, float)
    ):
        raise TypeError(
            "retraining.second_round_overkill_threshold must be a number"
        )
    if not 0.0 <= float(overkill_threshold) <= 1.0:
        raise ValueError(
            "retraining.second_round_overkill_threshold must be between 0 and 1"
        )
    maximum_rounds = retraining.get("max_adaptation_rounds", 2)
    if isinstance(maximum_rounds, bool) or not isinstance(maximum_rounds, int):
        raise TypeError("retraining.max_adaptation_rounds must be an integer")
    if maximum_rounds < 0:
        raise ValueError(
            "retraining.max_adaptation_rounds must be non-negative (0 means unlimited)"
        )
    if retraining.get("gate_scope", "cumulative") not in {
        "daily",
        "cumulative",
    }:
        raise ValueError("retraining.gate_scope must be daily or cumulative")
    small = retraining.get("small_sample_trigger", {"enabled": False})
    if (
        not isinstance(small, dict)
        or type(small.get("enabled", False)) is not bool
    ):
        raise TypeError(
            "retraining.small_sample_trigger requires a boolean enabled"
        )
    small_min = small.get("min_confirmed_ok", 5)
    if type(small_min) is not int or small_min < 1:
        raise ValueError(
            "small_sample_trigger.min_confirmed_ok must be a positive integer"
        )
    small_rate = small.get("overkill_threshold", 0.8)
    if type(small_rate) not in (int, float) or not 0 < small_rate <= 1:
        raise ValueError(
            "small_sample_trigger.overkill_threshold must be in (0, 1]"
        )
    threshold = raw.get("threshold") or {}
    if not isinstance(threshold, dict):
        raise TypeError("threshold must be a JSON object")
    if threshold.get("apply_mode", "none") not in {
        "none",
        "min_total_error",
        "zero_underkill",
        "underkill_limited",
        "q995_ok_only",
    }:
        raise ValueError("unsupported threshold.apply_mode")
    for key in ("zero_underkill_margin_abs", "zero_underkill_margin_relative"):
        margin = threshold.get(key, 1e-5)
        if type(margin) not in (int, float) or not 0 < margin < float("inf"):
            raise ValueError(f"threshold.{key} must be finite and positive")

    promotion = raw.get("model_promotion") or {}
    if not isinstance(promotion, dict):
        raise TypeError("model_promotion must be a JSON object")
    candidate_mode = (
        str(promotion.get("candidate_inference_mode", "offline"))
        .strip()
        .lower()
    )
    if candidate_mode not in {"offline", "full_shadow"}:
        raise ValueError(
            "model_promotion.candidate_inference_mode must be offline or full_shadow"
        )

    result = ProductionConfig(
        config_path=config_path,
        raw=raw,
        product=product,
        train_root=_resolve_path(
            config_path, paths.get("train_root"), "train_root"
        ),
        production_input_root=production_input_root,
        normalized_input_root=normalized_input_root,
        ingestion_quarantine_root=ingestion_quarantine_root,
        product_runs_root=product_runs_root,
        review_root=review_root,
        review_queue_root=review_queue_root,
        model_root=_resolve_path(
            config_path, paths.get("model_root"), "model_root"
        ),
        calibration_root=_resolve_path(
            config_path, paths.get("calibration_root"), "calibration_root"
        ),
        inference_history_root=inference_history_root,
        backbone=_resolve_path(config_path, paths.get("backbone"), "backbone"),
        default_backend=default_backend,
        component_overrides=overrides,
        capture_channels=capture_channels,
    )
    writable_paths = (
        result.train_root,
        result.production_input_root,
        result.normalized_input_root,
        result.ingestion_quarantine_root,
        result.product_runs_root,
        result.review_root,
        result.review_queue_root,
        result.model_root,
        result.calibration_root,
        result.inference_history_root,
    )
    isolation_value = raw.get("experiment_root")
    isolation_root = (
        _resolve_path(config_path, isolation_value, "experiment_root")
        if isolation_value
        else None
    )
    for destination in writable_paths:
        if any(
            part.casefold()
            in {
                "apl_系統_bicov_v2_3_fast_v4",
                "apl_系統_bicov_v2_3_fast_v5",
                "apl_系統_bicov_v2_3_fast_v6",
                "apl_系統_bicov_v2_3_fast_v7",
            }
            for part in destination.parts
        ):
            raise ValueError(
                f"v8 must not write to a v4/v5/v6/v7 workspace: {destination}"
            )
        if isolation_root is not None and not destination.is_relative_to(
            isolation_root
        ):
            raise ValueError(f"output escapes experiment_root: {destination}")
        if (
            destination != result.production_input_root
            and not destination.is_relative_to(
                Path(__file__).resolve().parent.parent
            )
        ):
            raise ValueError(
                f"development output escapes isolated workspace: {destination}"
            )
    monitor = raw.get("ng_monitor") or {}
    if not isinstance(monitor, dict):
        raise TypeError("ng_monitor must be a JSON object")
    if type(monitor.get("enabled", False)) is not bool:
        raise TypeError("ng_monitor.enabled must be true or false")
    if monitor.get("enabled"):
        from ng_monitor import Policy, isolated_path

        if not str(monitor.get("station") or "").strip():
            raise ValueError("ng_monitor.station is required")
        Policy(**monitor.get("policy", {}))
        isolated_path(
            _resolve_path(
                config_path,
                monitor.get("output_root") or "runtime/ng_monitor",
                "ng_monitor.output_root",
            )
        )
    continuous = raw.get("continuous_update") or {}
    if not isinstance(continuous, dict):
        raise TypeError("continuous_update must be a JSON object")
    if type(continuous.get("resume_finalized", False)) is not bool:
        raise TypeError(
            "continuous_update.resume_finalized must be true or false"
        )
    return result
