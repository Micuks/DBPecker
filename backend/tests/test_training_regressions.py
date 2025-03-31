import asyncio
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, patch
from tempfile import TemporaryDirectory

import numpy as np

os.environ["TRAINING_TEST_MODE"] = "true"
sys.path.append(str(Path(__file__).resolve().parents[1]))
from app.services.training_service import training_service as service
from app.services.diagnosis_service import diagnosis_service as diagnosis


class TrainingRegressionTests(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        stack.enter_context(patch.object(service, "data_dir", directory.name))
        stack.enter_context(patch.dict(sys.modules, {
            "app.services.k8s_service": SimpleNamespace(k8s_service=SimpleNamespace(
                ip_to_name_map={}, get_active_anomalies=AsyncMock(return_value=[])))
        }))
        stack.enter_context(patch.dict(os.environ, OB_USER="test", OB_PASSWORD="test", OB_PORT="2881"))
        from app.api import training
        self.api = training
        stack.enter_context(patch.object(training, "_anomaly_collection_in_progress", True))
        stack.enter_context(patch.object(training, "_normal_collection_in_progress", False))
        stack.enter_context(patch.object(training.metrics_service, "send_to_training", True))
        stack.enter_context(patch.object(service, "anomaly_groups", {"cpu_stress": 0}))
        stack.enter_context(patch.object(service, "_cache_task", None))
        self.addCleanup(service._clear_collection_state_unlocked)

    def test_grouped_windows(self):
        (self.root / "case_invalid").mkdir()
        for case in range(5):
            folder = self.root / f"case_normal_2025033100000{case}"
            folder.mkdir()
            (folder / "label.json").write_text('{"type":"normal"}')
            rows = [{"timestamp": str(t), "node": node, "metrics": {"cpu": {"usage": case}}}
                    for node in ("a", "b") for t in range(4)]
            (folder / "metrics.json").write_text(json.dumps(rows))

        def feature(snapshot):
            return [snapshot["metrics"]["cpu"]["usage"][-1]["value"]]

        with patch.object(diagnosis, "_process_metrics", side_effect=feature):
            X, y, groups = service.get_training_data(include_groups=True)
        self.assertEqual(len(X), 40)
        self.assertEqual(len(set(groups)), 5)
        self.assertTrue(all(g.endswith(str(int(x))) for g, x in zip(groups, X[:, 0])))
        with patch.object(diagnosis, "models_path", str(self.root)), \
             patch.object(diagnosis, "diagnosis") as model, \
             patch.object(diagnosis, "evaluate_model") as evaluate, \
             patch.multiple(diagnosis, active_model=None, model_path=None, metrics_path=None):
            diagnosis.train(X, y, groups)
            train = set(model.train.call_args.args[0][:, 0])
            test = set(evaluate.call_args.args[0][:, 0])
            self.assertEqual(train | test, set(range(5)))
            self.assertFalse(train & test)

    def test_single_case_rejected(self):
        with self.assertRaisesRegex(ValueError, "independent cases"):
            diagnosis.train(np.ones((5, 1)), np.zeros((5, 3)), np.zeros(5))

    def test_normal_collection_after_anomaly(self):
        async def collect():
            await service.start_collection("cpu_stress", "a")
            await self.api.stop_training_collection(self.api.TrainingStopRequest())
            self.assertFalse(self.api.metrics_service.send_to_training)
            await self.api.start_normal_collection()
            self.assertTrue(self.api.metrics_service.send_to_training)
            await service.add_metrics({"a": {"cpu": {"usage": 1}}})
            await self.api.stop_normal_collection()
            saved = next(self.root.glob("case_normal_*/metrics.json"))
            self.assertEqual(len(json.loads(saved.read_text())), 1)
        asyncio.run(collect())

    def test_failed_save_and_retry(self):
        async def collect():
            await service.start_collection("cpu_stress", "a")
            await service.add_metrics({"a": {"cpu": {"usage": 1}}})
            case = service.current_case
            request = self.api.TrainingStopRequest()
            with patch("json.dump", side_effect=[None, OSError("disk full")]):
                with self.assertRaises(self.api.HTTPException) as failure:
                    await self.api.stop_training_collection(request)
                self.assertEqual(failure.exception.status_code, 500)
            self.assertEqual(list(self.root.iterdir()), [])
            self.assertEqual(service.anomaly_groups["cpu_stress"], 0)
            self.assertEqual(len(service.metrics_buffer), 1)
            self.assertEqual(service.current_case, case)
            with self.assertRaises(RuntimeError):
                await service.start_normal_collection()
            await self.api.stop_training_collection(request)
            self.assertEqual(service.anomaly_groups["cpu_stress"], 1)
            self.assertIsNone(service.current_case)
            self.assertEqual(json.loads((self.root / case / "label.json").read_text())["metrics_count"], 1)
            self.assertEqual(len(json.loads((self.root / case / "metrics.json").read_text())), 1)
        asyncio.run(collect())


    def test_auto_stop_failure_can_be_retried(self):
        async def collect():
            await service.start_collection("cpu_stress", "a")
            await service.add_metrics({"a": {"cpu": {"usage": 1}}})
            case = service.current_case
            with patch("os.rename", side_effect=OSError("publish failed")):
                await service._auto_stop_collection(case, 0)
            self.assertEqual(service.current_case, case)
            self.assertEqual(len(service.metrics_buffer), 1)
            self.assertEqual(service.anomaly_groups["cpu_stress"], 0)
            await service.stop_anomaly_collection()
            self.assertTrue((self.root / case / "metrics.json").exists())
            self.assertEqual(service.anomaly_groups["cpu_stress"], 1)
        asyncio.run(collect())
