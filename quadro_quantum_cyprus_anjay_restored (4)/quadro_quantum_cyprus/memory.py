import json
import os

MEMORY_FILE = "memory.json"


def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("chat", [])
                return data
        except (OSError, json.JSONDecodeError):
            pass

    return {"chat": []}


def save_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=4, ensure_ascii=False)


def append_message(role, text):
    memory = load_memory()
    memory.setdefault("chat", []).append(f"{role}: {text}")
    save_memory(memory)
    return memory


memory = load_memory()
