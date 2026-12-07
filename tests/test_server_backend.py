"""Tests for the llama-server backend (no real model needed)."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from llm.server_backend import LlamaServerModel, find_server_binary


class _Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, body))
        payload = json.dumps({"choices": [{"message": {"content": '{"kind": "refusal"}'}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestServerBackend(unittest.TestCase):
    def test_chat_completion_posts_openai_style_request(self):
        httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.shutdown)
        model = object.__new__(LlamaServerModel)  # skip spawning a process
        model.base_url = f"http://127.0.0.1:{httpd.server_port}"
        result = model.create_chat_completion(
            [{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=50,
            response_format={"type": "json_object"}, stop=["x"])  # unknown llama-cpp-python kwargs are ignored
        self.assertEqual(result["choices"][0]["message"]["content"], '{"kind": "refusal"}')
        path, body = _Handler.seen[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual((body["temperature"], body["max_tokens"]), (0.0, 50))
        self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_find_server_binary_prefers_env_then_models_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "llama-server", "build")
            os.makedirs(nested)
            exe = os.path.join(nested, "llama-server.exe")
            open(exe, "w").close()
            with mock.patch.dict(os.environ, {"LLAMA_SERVER_BIN": ""}):
                self.assertEqual(os.path.normpath(find_server_binary(tmp)), os.path.normpath(exe))
            other = os.path.join(tmp, "custom.exe")
            open(other, "w").close()
            with mock.patch.dict(os.environ, {"LLAMA_SERVER_BIN": other}):
                self.assertEqual(find_server_binary(tmp), other)

    def test_missing_binary_or_model_falls_back_to_rules(self):
        from llm.client import LLMClient
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LLAMA_SERVER_BIN": ""}):
            client = LLMClient(models_dir=tmp)
            self.assertIsNone(client.model)
            self.assertIn("Fallback", client.backend_status)
            open(os.path.join(tmp, "gemma-4-E2B-it-Q4_K_M.gguf"), "w").close()
            with mock.patch("llm.client.find_server_binary", return_value=None):
                client = LLMClient(models_dir=tmp)
            self.assertIsNone(client.model)
            self.assertIn("llama-server", client.backend_status)

    def test_etl_lora_model_is_not_used_for_proposal_array_prompts(self):
        import pandas as pd
        from core.profiler import profile_dataset
        from llm.client import LLMClient

        class Exploding:
            def create_chat_completion(self, *a, **k):
                raise AssertionError("legacy proposal paths must not call the typed-action LoRA")

        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(models_dir=tmp)
            client.model, client.etl_lora_active = Exploding(), True
            df = pd.DataFrame({"name": [" a ", "b"], "qty": [1, 2]})
            cards = client.generate_custom_tool_proposals(profile_dataset(df), "do something unusual")
            self.assertIsInstance(cards, list)  # answered by the rule engine
            self.assertIsNotNone(client.generate_action.__self__)  # the action path is still available


if __name__ == "__main__":
    unittest.main()
