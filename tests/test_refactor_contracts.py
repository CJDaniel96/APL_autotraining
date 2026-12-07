"""Regression tests for deployment, result serialization, and model policy."""

import hashlib
import json
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from unittest import mock

from apl_autotraining.chiprc import config, service, yolo_rules
from apl_autotraining.cli import configure_site
from apl_autotraining.deployment import (
    data_root_bootstrap,
    engine_integrity,
    layout,
)
from apl_autotraining.nonchiprc.deployment import recovery
from apl_autotraining.nonchiprc.inference import adaptation_policy
from apl_autotraining.nonchiprc.receiving import line_adapter, rs_adapter
from apl_autotraining.tri import tri_result

ROOT = pathlib.Path(__file__).resolve().parents[1]


class IntegrityTest(unittest.TestCase):

    def test_delivery_chain_includes_the_refactored_modules(self):
        engine_root = ROOT / "nonchiprc"
        expected = engine_integrity.expected_file_hashes(engine_root)
        self.assertFalse(engine_integrity.changed_files(engine_root, expected))
        self.assertIn("deployment/tri_result.py", expected)
        self.assertIn("deployment/engine_integrity.py", expected)

    def test_manifest_rejects_unexpected_base_hash(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = pathlib.Path(temporary_directory)
            source = root / "SOURCE_COPY_MANIFEST.json"
            source.write_text(
                '{"files":{"service.py":"original"}}', encoding="utf-8"
            )
            patch = root / "POLICY_PATCH_MANIFEST.json"
            patch.write_text(
                json.dumps(
                    {
                        "source_manifest_sha256": hashlib.sha256(
                            source.read_bytes()
                        ).hexdigest(),
                        "files": {
                            "service.py": {
                                "before_sha256": "incorrect",
                                "sha256": "new",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Patch baseline mismatch"):
                engine_integrity.expected_file_hashes(root)

    def test_changed_files_resolves_windows_style_manifest_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = pathlib.Path(temporary_directory)
            target = root / "deployment/worker.py"
            target.parent.mkdir()
            target.write_bytes(b"worker")
            expected = {
                "deployment\\worker.py": hashlib.sha256(b"worker").hexdigest()
            }
            self.assertFalse(engine_integrity.changed_files(root, expected))
            target.unlink()
            self.assertEqual(
                engine_integrity.changed_files(root, expected), list(expected)
            )

    def test_mirror_includes_new_modules_and_preserves_the_hash_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory).resolve()
            source = ROOT / "nonchiprc"
            settings = data_root_bootstrap.load(
                source / "config/deployment.json"
            )
            engine_root = data_root_bootstrap.sync(source, root, settings)
            expected = engine_integrity.expected_file_hashes(engine_root)
            self.assertTrue(
                layout.manifest_path(
                    engine_root, "deployment/tri_result.py"
                ).is_file()
            )
            self.assertFalse(
                engine_integrity.changed_files(engine_root, expected)
            )

    def test_legacy_engine_upgrade_preserves_runtime_state(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = pathlib.Path(directory).resolve()
            source = ROOT / "nonchiprc"
            settings = data_root_bootstrap.load(
                source / "config/deployment.json"
            )
            engine = data_root / "engine"
            old_program = engine / "deployment/live.py"
            old_program.parent.mkdir(parents=True)
            old_program.write_text(
                "raise RuntimeError('legacy file ran')", encoding="utf-8"
            )
            snapshot = data_root / ".program_snapshot.json"
            old_core = {"deployment/live.py": "old"}
            data_root_bootstrap.atomic_json(
                snapshot,
                {
                    "schema_version": 2,
                    "policy": data_root_bootstrap.SNAPSHOT_POLICY,
                    "core_files": old_core,
                    "source_files": old_core,
                },
            )
            product = "REGISTERED_PRODUCT"
            products = {product: {"initial_ok_policy": "filename_ok"}}
            data_root_bootstrap.atomic_json(
                engine / "config/deployment.json",
                dict(settings, products=products),
            )
            product_path = engine / "config/products" / f"{product}.json"
            data_root_bootstrap.atomic_json(product_path, {"product": product})
            registry = engine / "runtime/models/registry.json"
            data_root_bootstrap.atomic_json(
                registry, {"models": {"record": {}}}
            )
            results = engine / "runtime/results.json"
            data_root_bootstrap.atomic_json(results, {"received": 1})
            database = engine / "runtime/queue.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE queue (status TEXT)")
                connection.execute("INSERT INTO queue VALUES ('WAITING')")
            connection.close()
            original = {
                path: path.read_bytes()
                for path in (product_path, registry, results, database)
            }
            snapshot_before = snapshot.read_bytes()
            with mock.patch.object(
                data_root_bootstrap, "active_entries", return_value=["worker"]
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "while BATs are running"
                ):
                    data_root_bootstrap.sync(source, data_root, settings)
            self.assertEqual(snapshot.read_bytes(), snapshot_before)
            self.assertFalse((engine / "python").exists())
            self.assertEqual(
                data_root_bootstrap.sync(source, data_root, settings), engine
            )
            current = data_root_bootstrap.load(
                engine / "config/deployment.json"
            )
            self.assertEqual(current["products"][product], products[product])
            for path, before in original.items():
                self.assertEqual(path.read_bytes(), before)
            live = layout.manifest_path(engine, "deployment/live.py")
            self.assertEqual(
                live,
                engine / "python/apl_autotraining/nonchiprc/deployment/live.py",
            )
            self.assertNotEqual(live.read_bytes(), old_program.read_bytes())
            live.unlink()
            data_root_bootstrap.sync(source, data_root, settings)
            self.assertTrue(live.is_file())

    def test_inference_child_uses_mirrored_package_and_validates_command(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = pathlib.Path(directory).resolve()
            source = ROOT / "nonchiprc"
            settings = data_root_bootstrap.load(
                source / "config/deployment.json"
            )
            engine = data_root_bootstrap.sync(source, data_root, settings)
            environment = layout.child_environment(engine)
            from apl_autotraining.nonchiprc.inference import inference_session

            request = {
                "id": "test-rejected-command",
                "command": layout.module_command(
                    layout.module_name("autotraining/production_runner.py"),
                    "--config",
                    data_root / "outside-engine.json",
                ),
            }
            command = layout.module_command(
                "apl_autotraining.nonchiprc.inference.inference_host",
                "--root",
                engine,
            )
            result = subprocess.run(
                command,
                env=environment,
                cwd=engine / "autotraining",
                input=json.dumps(request) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            responses = [
                json.loads(line.removeprefix(inference_session.RESPONSE_PREFIX))
                for line in result.stdout.splitlines()
                if line.startswith(inference_session.RESPONSE_PREFIX)
            ]
            self.assertEqual(len(responses), 1, result.stdout + result.stderr)
            self.assertEqual(responses[0]["id"], request["id"])
            self.assertFalse(responses[0]["ok"])
            self.assertIn(
                "Unexpected production inference command", responses[0]["error"]
            )

    def test_recovery_checks_the_active_package_and_rejects_legacy_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = pathlib.Path(directory).resolve()
            source = ROOT / "nonchiprc"
            settings = data_root_bootstrap.load(
                source / "config/deployment.json"
            )
            engine = data_root_bootstrap.sync(source, data_root, settings)
            config_path = engine / "config/execution.json"
            registry_path = engine / "runtime/registry.json"
            code_path = layout.manifest_path(
                engine, "autotraining/production_runner.py"
            )
            old_code = engine / "autotraining/production_runner.py"
            for path in (config_path, registry_path, old_code):
                path.write_bytes(b"legacy")
            checksum = hashlib.sha256(b"legacy").hexdigest()
            receipt = {
                "config": str(config_path),
                "registry": str(registry_path),
                "config_sha256": checksum,
                "registry_sha256": checksum,
                "engine": {
                    "production_runner.py": hashlib.sha256(
                        code_path.read_bytes()
                    ).hexdigest()
                },
            }
            context = SimpleNamespace(root=engine)
            recovery.validate_execution(context, receipt)
            receipt["engine"]["production_runner.py"] = checksum
            with self.assertRaisesRegex(
                ValueError, "Recovery inference code changed"
            ):
                recovery.validate_execution(context, receipt)


class AdapterLoadingTest(unittest.TestCase):

    def test_loads_line_and_review_adapters_by_their_existing_names(self):
        for name in ("apl", "ks"):
            with self.subTest(line_adapter=name):
                self.assertEqual(
                    line_adapter.load({"line_adapter": name}).__name__.rsplit(
                        ".", 1
                    )[-1],
                    name,
                )
        for name in ("apl", "apl_manual", "bak", "ks", "legacy"):
            with self.subTest(rs_adapter=name):
                context = SimpleNamespace(settings={"rs_adapter": name})
                self.assertEqual(
                    rs_adapter.load(context).__name__.rsplit(".", 1)[-1],
                    {"legacy": "ks", "bak": "ks"}.get(name, name),
                )


class SiteSetupTest(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.bundle = pathlib.Path(directory.name).resolve() / "bundle"
        for relative in (
            "deployment_site.json",
            "nonchiprc/config/deployment.json",
            "nonchiprc/config/production_ks.json",
            "nonchiprc/config/product_template.json",
            "nonchiprc/config/tri_integration.json",
            "chiprc/config.json",
        ):
            target = self.bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        backbone = self.bundle / "assets/dinov2-with-registers-base"
        backbone.mkdir(parents=True)
        for filename in (
            "model.safetensors",
            "config.json",
            "preprocessor_config.json",
        ):
            (backbone / filename).touch()

    def test_writes_shared_python_and_paths_for_both_services(self):
        result = configure_site.configure_site(
            self.bundle, pathlib.Path(sys.executable)
        )
        self.assertEqual(result["status"], "CONFIGURED")
        runtime = data_root_bootstrap.load(self.bundle / "runtimes.json")
        settings = data_root_bootstrap.load(
            self.bundle / "nonchiprc/config/deployment.json"
        )
        self.assertEqual(runtime["chiprc_python"], settings["python"])
        self.assertEqual(
            pathlib.Path(settings["data_root"]), self.bundle / "data"
        )
        self.assertTrue(pathlib.Path(result["aoi_inbox"]).is_dir())

    def test_bad_chiprc_settings_do_not_partially_apply(self):
        station_path = self.bundle / "deployment_site.json"
        station = data_root_bootstrap.load(station_path)
        station["chiprc_port"] = "invalid"
        station_path.write_text(json.dumps(station), encoding="utf-8")
        deployment_path = self.bundle / "nonchiprc/config/deployment.json"
        original = deployment_path.read_bytes()
        with self.assertRaises(ValueError):
            configure_site.configure_site(
                self.bundle, pathlib.Path(sys.executable)
            )
        self.assertEqual(deployment_path.read_bytes(), original)
        self.assertFalse((self.bundle / "SITE_CONFIGURED.json").exists())


class TriResultTest(unittest.TestCase):

    def test_type2_keeps_other_board_unjudged_without_fabricating_results(self):
        plan = {
            "components": [
                {"board": 1, "component": "R1", "window_names": ["W1"]},
                {"board": 1, "component": "R2"},
                {"board": 2, "component": "C1"},
            ],
            "identity": {"boards": {"1": "BOARD1", "2": "BOARD2"}},
            "station": "TRI",
            "timestamp": "2026-12-04T10:00:00",
            "product": "BOARD",
            "barcode": "PANEL",
            "window_output": "xml_names_empty_status",
        }
        result = tri_result.machine_json(plan, {("1", "R1"): "OK"}, "type2")
        self.assertEqual(result["panel_status"], "NG")
        self.assertEqual(
            result["boards"],
            [
                {
                    "sn": "BOARD1",
                    "status": "NG",
                    "components": [
                        {
                            "component_name": "R1",
                            "component_status": "OK",
                            "windows": [
                                {"window_status": "", "window_name": "W1"}
                            ],
                        }
                    ],
                }
            ],
        )

    def test_type1_preserves_station_fields_and_sorts_components(self):
        plan = {
            "components": [
                {"board": 1, "component": "R2"},
                {"board": 1, "component": "R1"},
            ],
            "station": "TRI",
            "timestamp": "2026-12-04T10:00:00",
            "product": "BOARD",
            "barcode": "PANEL",
        }
        decisions = {("1", "R2"): "OK", ("1", "R1"): "NG"}
        result = tri_result.machine_json(plan, decisions, "type1")
        self.assertEqual(result["ModelName"], "BOARD")
        self.assertEqual(result["status"], "NG")
        self.assertEqual(
            result["keys"],
            [
                {"key_name": "R1", "box_name": "", "ai_result": "NG"},
                {"key_name": "R2", "box_name": "", "ai_result": "OK"},
            ],
        )


class ChiprcProcessingTest(unittest.TestCase):

    def test_journaled_result_publishes_and_archives_with_a_fake_predictor(
        self,
    ):
        class FakePredictor:

            def infer(self, source, _job_id, _crop):
                return yolo_rules.Decision(
                    source.name == "ok.jpg", "fixture", ""
                )

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            bom_file = root / "bom.txt"
            bom_file.write_text("CHIP_TEST\n", encoding="utf-8")
            bundle_config = config.Config.model_validate(
                {
                    "paths": {"bom_list": str(bom_file)},
                    "watch": {"stable_seconds": 0},
                }
            ).resolve_paths(root)
            bundle_config.prepare(require_model=False)
            for filename in ("ok.jpg", "ng.jpg"):
                (bundle_config.paths.image_input / filename).write_bytes(
                    b"fixture"
                )
            xml_path = (
                bundle_config.paths.xml_input / "20261204100000_BOARD1.xml"
            )
            xml_path.write_text(
                '<Panel><Board><Component CompName="R1" Type="CHIP_TEST" Status="False Call">'
                '<CompImage><Image PicPath="ok.jpg" X1="0" Y1="0" X2="8" Y2="8"/>'
                '<Image PicPath="ng.jpg" X1="0" Y1="0" X2="8" Y2="8"/></CompImage>'
                "</Component></Board></Panel>",
                encoding="utf-8",
            )
            worker = service.Service(bundle_config, FakePredictor())
            try:
                worker.tick()
                result_path = bundle_config.paths.xml_output / xml_path.name
                component = ET.parse(result_path).find("./Board/Component")
                self.assertEqual(component.get("AI_result"), "NG")
                self.assertEqual(worker.state.counts().get("done"), 1)
                self.assertFalse(xml_path.exists())
            finally:
                worker.close()


class AdaptationPolicyTest(unittest.TestCase):

    def test_round_limits_and_first_review_actions(self):
        self.assertFalse(adaptation_policy.round_limit_reached(99, 0))
        self.assertTrue(adaptation_policy.round_limit_reached(2, 2))
        settings = dict(
            adaptation_round=0,
            minimum_second_round_ok=10,
            second_round_overkill_threshold=0.3,
            maximum_rounds=2,
        )
        scenarios = [
            (0, 0, "WAITING_FIRST_REVIEW"),
            (3, 0, "CALIBRATE"),
            (3, 1, "TRAIN_CANDIDATE"),
        ]
        for reviewed, hard_ok, expected in scenarios:
            with self.subTest(reviewed=reviewed, hard_ok=hard_ok):
                self.assertEqual(
                    adaptation_policy.decide_action(
                        stats=dict(
                            tracked_review_images=reviewed,
                            hard_ok=hard_ok,
                            confirmed_ok=reviewed,
                            overkill_rate=0.0,
                        ),
                        **settings,
                    )[0],
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
