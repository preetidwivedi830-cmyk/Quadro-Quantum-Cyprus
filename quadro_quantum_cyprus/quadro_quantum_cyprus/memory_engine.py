"""
laugh i have more memory than faizan 5kg bullet??
"""
# ============================================================
# ANJAY AI — PERMANENT + CONVERSATION + MINUTE MEMORY ENGINE
# ============================================================

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MEMORY_DIR = BASE_DIR / "memory"

PERMANENT_FILE = MEMORY_DIR / "memory.txt"
CONVERSATION_FILE = MEMORY_DIR / "conversation_memory.json"
MINUTE_FILE = MEMORY_DIR / "minute_memory.json"

MAX_CONVERSATION_MESSAGES = 500
DEFAULT_MINUTE_TTL = 300

_LOCK = threading.RLock()


# ============================================================
# TIME
# ============================================================

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return utc_now().isoformat()


def parse_time(value: str) -> Optional[datetime]:
    try:
        result = datetime.fromisoformat(value)

        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)

        return result

    except Exception:
        return None


# ============================================================
# INITIALIZATION
# ============================================================

def initialize_memory() -> None:
    with _LOCK:
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)

        # NEVER overwrite an existing permanent memory file.
        if not PERMANENT_FILE.exists():
            PERMANENT_FILE.write_text(
                "# ANJAY PERMANENT MEMORY\n"
                "# APPEND-ONLY MEMORY\n"
                "# Entries are never automatically deleted.\n"
                "# ==================================================\n\n",
                encoding="utf-8",
            )

        if not CONVERSATION_FILE.exists():
            _atomic_write_json(
                CONVERSATION_FILE,
                {
                    "version": 1,
                    "messages": [],
                },
            )

        if not MINUTE_FILE.exists():
            _atomic_write_json(
                MINUTE_FILE,
                {
                    "version": 1,
                    "entries": [],
                },
            )


# ============================================================
# JSON STORAGE
# ============================================================

def _atomic_write_json(
    path: Path,
    data: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temp_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temp_path,
            path,
        )

    except Exception:

        try:
            os.remove(temp_path)
        except OSError:
            pass

        raise


def _read_json(
    path: Path,
    default: Any,
) -> Any:

    if not path.exists():
        return default

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except Exception:
        return default


# ============================================================
# ID
# ============================================================

def _make_id(
    prefix: str,
    text: str,
) -> str:

    raw = (
        f"{prefix}|"
        f"{now_iso()}|"
        f"{text}"
    ).encode("utf-8")

    digest = hashlib.sha256(
        raw
    ).hexdigest()[:16]

    return f"{prefix}-{digest}"


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def _normalize(text: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        str(text).strip().lower(),
    )


# ============================================================
# PERMANENT MEMORY
# ============================================================

def load_permanent_memory() -> str:

    initialize_memory()

    with _LOCK:
        try:
            return PERMANENT_FILE.read_text(
                encoding="utf-8"
            )
        except Exception:
            return ""


def permanent_memory_exists(
    text: str,
) -> bool:

    normalized = _normalize(text)

    if not normalized:
        return False

    existing = _normalize(
        load_permanent_memory()
    )

    return normalized in existing


def save_permanent_memory(
    text: str,
    category: str = "GENERAL",
    importance: str = "normal",
    source: str = "user",
) -> Optional[str]:

    text = str(text).strip()

    if not text:
        return None

    initialize_memory()

    with _LOCK:

        if permanent_memory_exists(text):
            return None

        memory_id = _make_id(
            "PM",
            text,
        )

        entry = (
            f"[{memory_id}]\n"
            f"timestamp={now_iso()}\n"
            f"category={str(category).upper()}\n"
            f"importance={importance}\n"
            f"source={source}\n"
            f"memory={text}\n"
            f"status=ACTIVE\n"
            f"\n"
        )

        # APPEND ONLY.
        with PERMANENT_FILE.open(
            "a",
            encoding="utf-8",
        ) as file:

            file.write(entry)
            file.flush()
            os.fsync(file.fileno())

        return memory_id


def correct_permanent_memory(
    memory_id: str,
    corrected_text: str,
) -> Optional[str]:

    corrected_text = str(
        corrected_text
    ).strip()

    if not corrected_text:
        return None

    return save_permanent_memory(
        text=(
            f"CORRECTION OF "
            f"{memory_id}: "
            f"{corrected_text}"
        ),
        category="CORRECTION",
        importance="high",
        source="memory_correction",
    )


def get_permanent_memories() -> List[Dict[str, str]]:

    content = load_permanent_memory()

    if not content:
        return []

    blocks = re.split(
        r"\n(?=\[PM-[^\]]+\])",
        content,
    )

    memories = []

    for block in blocks:

        block = block.strip()

        if not block.startswith("[PM-"):
            continue

        match = re.match(
            r"\[([^\]]+)\]",
            block,
        )

        if not match:
            continue

        memory_id = match.group(1)

        def field(name: str) -> str:

            result = re.search(
                rf"^{re.escape(name)}=(.*)$",
                block,
                re.MULTILINE,
            )

            return (
                result.group(1).strip()
                if result
                else ""
            )

        memories.append(
            {
                "id": memory_id,
                "timestamp": field("timestamp"),
                "category": field("category"),
                "importance": field("importance"),
                "source": field("source"),
                "memory": field("memory"),
                "status": field("status"),
            }
        )

    return memories


# ============================================================
# CONVERSATION MEMORY
# ============================================================

def _load_conversation() -> Dict[str, Any]:

    data = _read_json(
        CONVERSATION_FILE,
        {
            "version": 1,
            "messages": [],
        },
    )

    if not isinstance(data, dict):
        data = {
            "version": 1,
            "messages": [],
        }

    if not isinstance(
        data.get("messages"),
        list,
    ):
        data["messages"] = []

    return data


def save_conversation_message(
    role: str,
    content: str,
    conversation_id: str = "default",
    metadata: Optional[
        Dict[str, Any]
    ] = None,
) -> str:

    content = str(content).strip()

    if not content:
        raise ValueError(
            "Conversation content cannot be empty."
        )

    role = str(role).lower().strip()

    if role not in {
        "user",
        "assistant",
        "system",
        "tool",
    }:
        role = "user"

    message_id = _make_id(
        "CM",
        content,
    )

    message = {
        "id": message_id,
        "timestamp": now_iso(),
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "metadata": metadata or {},
    }

    initialize_memory()

    with _LOCK:

        data = _load_conversation()

        data["messages"].append(
            message
        )

        if (
            len(data["messages"])
            > MAX_CONVERSATION_MESSAGES
        ):
            data["messages"] = data[
                "messages"
            ][-MAX_CONVERSATION_MESSAGES:]

        _atomic_write_json(
            CONVERSATION_FILE,
            data,
        )

    return message_id


def load_conversation_memory(
    conversation_id: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:

    initialize_memory()

    with _LOCK:

        messages = _load_conversation()[
            "messages"
        ]

        if conversation_id is not None:
            messages = [
                message
                for message in messages
                if message.get(
                    "conversation_id"
                ) == conversation_id
            ]

        if limit is not None:
            messages = messages[
                -max(0, int(limit)):
            ]

        return list(messages)


def clear_conversation(
    conversation_id: str,
) -> int:

    initialize_memory()

    with _LOCK:

        data = _load_conversation()

        old = data["messages"]

        new = [
            message
            for message in old
            if message.get(
                "conversation_id"
            ) != conversation_id
        ]

        removed = len(old) - len(new)

        data["messages"] = new

        _atomic_write_json(
            CONVERSATION_FILE,
            data,
        )

        return removed


# ============================================================
# MINUTE MEMORY
# ============================================================

def _load_minute() -> Dict[str, Any]:

    data = _read_json(
        MINUTE_FILE,
        {
            "version": 1,
            "entries": [],
        },
    )

    if not isinstance(data, dict):
        data = {
            "version": 1,
            "entries": [],
        }

    if not isinstance(
        data.get("entries"),
        list,
    ):
        data["entries"] = []

    return data


def cleanup_minute_memory() -> int:

    initialize_memory()

    now = utc_now()

    with _LOCK:

        data = _load_minute()

        old_entries = data["entries"]

        active_entries = []

        for entry in old_entries:

            expires = parse_time(
                entry.get(
                    "expires_at",
                    "",
                )
            )

            if expires is None:
                continue

            if expires > now:
                active_entries.append(
                    entry
                )

        removed = (
            len(old_entries)
            - len(active_entries)
        )

        if removed:
            data["entries"] = active_entries

            _atomic_write_json(
                MINUTE_FILE,
                data,
            )

        return removed


def save_minute_memory(
    text: str,
    ttl_seconds: int = DEFAULT_MINUTE_TTL,
    category: str = "CONTEXT",
    metadata: Optional[
        Dict[str, Any]
    ] = None,
) -> str:

    text = str(text).strip()

    if not text:
        raise ValueError(
            "Minute memory cannot be empty."
        )

    ttl_seconds = max(
        1,
        int(ttl_seconds),
    )

    cleanup_minute_memory()

    created = utc_now()

    expires = (
        created
        + timedelta(
            seconds=ttl_seconds
        )
    )

    memory_id = _make_id(
        "MM",
        text,
    )

    entry = {
        "id": memory_id,
        "created_at": created.isoformat(),
        "expires_at": expires.isoformat(),
        "category": category,
        "content": text,
        "metadata": metadata or {},
    }

    initialize_memory()

    with _LOCK:

        data = _load_minute()

        data["entries"].append(
            entry
        )

        _atomic_write_json(
            MINUTE_FILE,
            data,
        )

    return memory_id


def load_minute_memory(
    category: Optional[str] = None,
) -> List[Dict[str, Any]]:

    cleanup_minute_memory()

    with _LOCK:

        entries = _load_minute()[
            "entries"
        ]

        if category is not None:
            entries = [
                entry
                for entry in entries
                if entry.get(
                    "category"
                ) == category
            ]

        return list(entries)


def clear_minute_memory() -> int:

    initialize_memory()

    with _LOCK:

        data = _load_minute()

        count = len(
            data["entries"]
        )

        data["entries"] = []

        _atomic_write_json(
            MINUTE_FILE,
            data,
        )

        return count


# ============================================================
# SEARCH
# ============================================================

def _score(
    query: str,
    text: str,
) -> int:

    query = _normalize(query)
    text = _normalize(text)

    if not query or not text:
        return 0

    score = 0

    if query in text:
        score += 100

    terms = re.findall(
        r"[a-zA-Z0-9_]+",
        query,
    )

    for term in terms:

        if len(term) < 2:
            continue

        if term in text:
            score += 10

    return score


def search_memory(
    query: str,
    include_permanent: bool = True,
    include_conversation: bool = True,
    include_minute: bool = True,
    limit: int = 20,
) -> List[Dict[str, Any]]:

    query = str(query).strip()

    if not query:
        return []

    results = []

    # --------------------------------------------------------
    # PERMANENT
    # --------------------------------------------------------

    if include_permanent:

        for memory in get_permanent_memories():

            score = _score(
                query,
                memory.get(
                    "memory",
                    "",
                ),
            )

            if score > 0:

                results.append(
                    {
                        "layer": "permanent",
                        "score": score,
                        **memory,
                    }
                )

    # --------------------------------------------------------
    # CONVERSATION
    # --------------------------------------------------------

    if include_conversation:

        for message in load_conversation_memory():

            score = _score(
                query,
                message.get(
                    "content",
                    "",
                ),
            )

            if score > 0:

                results.append(
                    {
                        "layer": "conversation",
                        "score": score,
                        **message,
                    }
                )

    # --------------------------------------------------------
    # MINUTE
    # --------------------------------------------------------

    if include_minute:

        for entry in load_minute_memory():

            score = _score(
                query,
                entry.get(
                    "content",
                    "",
                ),
            )

            if score > 0:

                results.append(
                    {
                        "layer": "minute",
                        "score": score,
                        **entry,
                    }
                )

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:max(1, int(limit))]


# ============================================================
# MEMORY CONTEXT
# ============================================================

def build_memory_context(
    query: str,
    conversation_id: str = "default",
    permanent_limit: int = 10,
    conversation_limit: int = 10,
    minute_limit: int = 10,
) -> str:

    cleanup_minute_memory()

    sections = []

    # --------------------------------------------------------
    # PERMANENT
    # --------------------------------------------------------

    permanent = search_memory(
        query=query,
        include_permanent=True,
        include_conversation=False,
        include_minute=False,
        limit=permanent_limit,
    )

    if permanent:

        lines = [
            "=== PERMANENT MEMORY ==="
        ]

        for item in permanent:

            lines.append(
                f"[{item['id']}] "
                f"{item['memory']}"
            )

        sections.append(
            "\n".join(lines)
        )

    # --------------------------------------------------------
    # CONVERSATION
    # --------------------------------------------------------

    conversation = (
        load_conversation_memory(
            conversation_id=
                conversation_id,
            limit=
                conversation_limit,
        )
    )

    if conversation:

        lines = [
            "=== CONVERSATION MEMORY ==="
        ]

        for message in conversation:

            lines.append(
                f"{message['role']}: "
                f"{message['content']}"
            )

        sections.append(
            "\n".join(lines)
        )

    # --------------------------------------------------------
    # MINUTE
    # --------------------------------------------------------

    minute = search_memory(
        query=query,
        include_permanent=False,
        include_conversation=False,
        include_minute=True,
        limit=minute_limit,
    )

    if minute:

        lines = [
            "=== MINUTE MEMORY ==="
        ]

        for item in minute:

            lines.append(
                f"[{item['id']}] "
                f"{item['content']}"
            )

        sections.append(
            "\n".join(lines)
        )

    return (
        "\n\n".join(sections)
        if sections
        else ""
    )


# ============================================================
# EXPLICIT PERMANENT MEMORY DETECTION
# ============================================================

PERMANENT_TRIGGERS = (
    "remember this",
    "remember that",
    "remember",
    "save this",
    "store this",
    "keep this in memory",
    "from now on",
    "going forward",
    "permanently",
    "my requirement",
    "my preference",
)


def is_permanent_memory_request(
    text: str,
) -> bool:

    lowered = str(text).lower().strip()

    return any(
        trigger in lowered
        for trigger in PERMANENT_TRIGGERS
    )


def save_explicit_memory(
    text: str,
    category: str = "USER_REQUIREMENT",
) -> Optional[str]:

    if not is_permanent_memory_request(
        text
    ):
        return None

    return save_permanent_memory(
        text=text,
        category=category,
        importance="high",
        source="explicit_user_request",
    )


# ============================================================
# STATISTICS
# ============================================================

def memory_stats() -> Dict[str, Any]:

    initialize_memory()

    cleanup_minute_memory()

    permanent = (
        get_permanent_memories()
    )

    conversation = (
        load_conversation_memory()
    )

    minute = (
        load_minute_memory()
    )

    return {
        "memory_directory":
            str(MEMORY_DIR),

        "permanent_file":
            str(PERMANENT_FILE),

        "conversation_file":
            str(CONVERSATION_FILE),

        "minute_file":
            str(MINUTE_FILE),

        "permanent_count":
            len(permanent),

        "conversation_count":
            len(conversation),

        "minute_count":
            len(minute),
    }


# ============================================================
# COMPLETE MEMORY
# ============================================================

def get_all_memory(
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:

    cleanup_minute_memory()

    return {
        "permanent":
            get_permanent_memories(),

        "conversation":
            load_conversation_memory(
                conversation_id=
                    conversation_id
            ),

        "minute":
            load_minute_memory(),
    }


# ============================================================
# INITIALIZE
# ============================================================

initialize_memory()


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ANJAY MEMORY ENGINE")
    print("=" * 60)

    print()

    stats = memory_stats()

    for key, value in stats.items():
        print(
            f"{key}: {value}"
        )

    print()
    print(
        "Memory engine initialized."
    )
