"""Unit tests for dataset generation, LoRA fine-tuning, and export pipeline."""

import json
import os
import tempfile
import unittest

from training.train_lora import train_lora_adapter, load_jsonl_dataset
from training.export_adapters import export_and_convert_lora_to_gguf


class TestTrainingPipeline(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory(prefix="dpa-training-test-")
        self.test_data_dir = os.path.join(self._temp_dir.name, "data")
        self.test_model_dir = os.path.join(self._temp_dir.name, "model")
        os.makedirs(self.test_data_dir, exist_ok=True)
        os.makedirs(self.test_model_dir, exist_ok=True)

    def tearDown(self):
        self._temp_dir.cleanup()


    def test_train_lora_dry_run(self):
        dataset_path = os.path.join(self.test_data_dir, "minimal.jsonl")
        with open(dataset_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"messages": [
                {"role": "system", "content": "Safe ETL assistant."},
                {"role": "user", "content": "trim city"},
                {"role": "assistant", "content": json.dumps({"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": ["city"]}}})}
            ]}) + "\n")

        res = train_lora_adapter(
            base_model_name="google/gemma-4-E2B-it",
            dataset_path=dataset_path,
            output_dir=self.test_model_dir,
            dry_run=True
        )
        self.assertEqual(res["status"], "validated")
        self.assertFalse(res["weights_created"])
        self.assertTrue(os.path.exists(os.path.join(self.test_model_dir, "training_config.json")))

    def test_export_adapters_dry_run(self):
        target_gguf = os.path.join(self._temp_dir.name, "test_export.gguf")
        exported = export_and_convert_lora_to_gguf(
            adapter_dir=self.test_model_dir,
            output_gguf=target_gguf,
            dry_run=True
        )
        self.assertEqual(exported, target_gguf + ".json")
        self.assertFalse(os.path.exists(target_gguf))
        with open(exported, encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["status"], "dry_run_only")
        self.assertFalse(manifest["weights_created"])
        self.assertFalse(manifest["conversion_performed"])


if __name__ == "__main__":
    unittest.main()
