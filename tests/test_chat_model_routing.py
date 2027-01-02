import ast
import os
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "quadro_quantum_cyprus/quadro_quantum_cyprus/app/main.py"
tree = ast.parse(PATH.read_text(encoding="utf-8"))
functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in {"_groq_chat_reply", "general_chat_reply"}]
app = types.ModuleType("chat_routing")
app.os = os
app.HTTPException = RuntimeError
app.gemini_reply = lambda prompt: "fallback"
exec(compile(ast.Module(body=functions, type_ignores=[]), str(PATH), "exec"), app.__dict__)


class ChatModelRoutingTests(unittest.TestCase):
    def test_groq_primary(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test"}, clear=True), \
             patch.object(app, "_groq_chat_reply", return_value="answer") as groq, \
             patch.object(app, "gemini_reply") as gemini:
            self.assertEqual(app.general_chat_reply("hello"), ("answer", "Groq / openai/gpt-oss-120b"))
            groq.assert_called_once_with("hello")
            gemini.assert_not_called()

    def test_fallback_on_provider_failure(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test", "ANJAY_ENABLE_GEMINI_FALLBACK": "1"}, clear=True), \
             patch.object(app, "_groq_chat_reply", side_effect=RuntimeError("unavailable")), \
             patch.object(app, "gemini_reply", return_value="fallback"):
            self.assertEqual(app.general_chat_reply("hello"), ("fallback", "Gemini / gemini-2.5-flash"))

    def test_fallback_without_key(self):
        with patch.dict(os.environ, {"ANJAY_ENABLE_GEMINI_FALLBACK": "1"}, clear=True), \
             patch.object(app, "_groq_chat_reply") as groq, \
             patch.object(app, "gemini_reply", return_value="fallback"):
            self.assertEqual(app.general_chat_reply("hello")[0], "fallback")
            groq.assert_not_called()

    def test_gemini_is_not_used_by_default(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}, clear=True), \
             patch.object(app, "gemini_reply") as gemini:
            with self.assertRaises(RuntimeError):
                app.general_chat_reply("hello")
            gemini.assert_not_called()


if __name__ == "__main__":
    unittest.main()
