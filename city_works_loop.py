import datetime
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Completion Backends
#
# The loop talks to a single `complete(prompt) -> str` seam so the same
# executor/judge/ledger machinery runs against either:
#   - OmniRouteBackend: a real model via the local OmniRoute gateway
#   - LocalMythosBackend: the untrained OpenMythos model (mechanics demo only)
# Selected via CITY_WORKS_BACKEND=omniroute|local (default: omniroute).
# ---------------------------------------------------------------------------


class OmniRouteBackend:
    """OpenAI-compatible chat completions via the OmniRoute gateway."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        self.base_url = (
            base_url or os.environ.get("CITY_WORKS_OMNIROUTE_URL", "http://localhost:20128")
        ).rstrip("/")
        self.model = model or os.environ.get("CITY_WORKS_MODEL", "auto/chat")

    def complete(self, prompt: str, max_tokens: int = 1024) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "stream": False,
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                # OmniRoute 503s the default Python-urllib User-Agent
                "User-Agent": "city-works-loop/1.0",
            },
        )
        data = None
        last_error: Optional[Exception] = None
        for attempt in range(3):
            if attempt:
                time.sleep(2 * attempt)
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = json.loads(response.read())
                break
            except urllib.error.URLError as e:
                # Covers connection failures and HTTP errors (503 etc.) alike;
                # the gateway's transient provider hiccups deserve a second chance
                last_error = e
        if data is None:
            raise RuntimeError(
                f"OmniRoute unreachable at {self.base_url} ({last_error}). "
                "Start the gateway or set CITY_WORKS_BACKEND=local."
            ) from last_error
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Unexpected OmniRoute response: {json.dumps(data)[:500]}") from e
        return (content or "").strip()


class LocalMythosBackend:
    """The untrained OpenMythos model. Output is noise; only the loop mechanics matter."""

    def __init__(self):
        # Mock transformers/tokenizers before open_mythos imports them, to bypass
        # version conflicts in this environment. Kept inside the constructor so the
        # omniroute path never pays the torch import cost.
        import sys
        import types
        from unittest.mock import MagicMock

        def mock_tokenizer(model_id):
            mock = MagicMock()
            mock.vocab_size = 1000
            mock.encode.side_effect = lambda text, add_special_tokens=False: [
                ord(c) % 1000 for c in text
            ]
            mock.decode.side_effect = lambda ids, skip_special_tokens=True: "".join(
                chr(i) for i in ids
            )
            return mock

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = MagicMock()
        # MythosTokenizer calls AutoTokenizer.from_pretrained(model_id), not AutoTokenizer(model_id)
        fake_transformers.AutoTokenizer.from_pretrained = MagicMock(side_effect=mock_tokenizer)
        sys.modules.setdefault("transformers", fake_transformers)
        sys.modules.setdefault("tokenizers", types.ModuleType("tokenizers"))

        import torch

        from open_mythos.main import MythosConfig, OpenMythos
        from open_mythos.tokenizer import MythosTokenizer

        self._torch = torch
        cfg = MythosConfig(
            vocab_size=1000,
            dim=256,
            n_heads=8,
            max_loop_iters=4,
            prelude_layers=1,
            coda_layers=1,
        )
        self.model = OpenMythos(cfg)
        self.tokenizer = MythosTokenizer()

    def complete(self, prompt: str, max_tokens: int = 1024) -> str:
        torch = self._torch
        ids = torch.tensor(
            [self.tokenizer.encode(prompt)],
            device=self.model.embed.weight.device,
            dtype=torch.long,
        )
        with torch.no_grad():
            out_ids = self.model.generate(ids, max_new_tokens=min(max_tokens, 128), n_loops=4)
        return self.tokenizer.decode(out_ids[0].tolist())


def make_backend(name: str):
    if name == "omniroute":
        return OmniRouteBackend()
    if name == "local":
        return LocalMythosBackend()
    raise ValueError(f"unknown backend '{name}' (expected 'omniroute' or 'local')")


# ---------------------------------------------------------------------------
# Learning Ledger Manager
# ---------------------------------------------------------------------------

class LearningLedger:
    def __init__(self, path: Path):
        self.path = path
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("# City Works Autonomous Loop - Learning Ledger\n\nNo tasks recorded yet.\n")

    def get_last_lesson(self, task_name: str) -> Optional[Dict[str, Any]]:
        """Find the last recorded lesson for a specific task."""
        if not self.path.exists(): return None
        content = self.path.read_text()
        # Pattern for task entries: ## [Date] | [Task Name]
        pattern = rf"## .*? \| {re.escape(task_name)}\n(.*?)(?=\n##|$)"
        match = re.search(pattern, content, re.DOTALL)
        if not match:
            return None

        block = match.group(1)

        def extract(key):
            m = re.search(rf"- \*\*{key}\*\*:\s*(.*)", block)
            # Prompts are stored backtick-wrapped; strip so they don't leak into reuse
            return m.group(1).strip().strip("`") if m else None

        outcome = extract("Outcome")
        if outcome not in ["FAIL", "PARTIAL", "PASS"]:
            return None

        return {
            "attempt": extract("Attempt"),
            "prompt": extract("Prompt"),
            "outcome": outcome,
            "lesson": extract("Lesson"),
            "refined_prompt": extract("Refined Prompt")
        }

    def append_entry(self, task_name: str, attempt: int, prompt: str, outcome: str, lesson: str, refined_prompt: str):
        """Append a new entry to the ledger."""
        # Keep every field single-line so get_last_lesson's line-based regex can read it back
        prompt = " ".join(prompt.split())
        lesson = " ".join(lesson.split())
        refined_prompt = " ".join(refined_prompt.split())
        date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = (
            f"## {date_str} | {task_name}\n"
            f"- **Attempt**: {attempt}\n"
            f"- **Prompt**: `{prompt}`\n"
            f"- **Outcome**: {outcome}\n"
            f"- **Lesson**: {lesson}\n"
            f"- **Refined Prompt**: `{refined_prompt}`\n"
            "---\n"
        )
        with open(self.path, "a") as f:
            f.write(entry)

# ---------------------------------------------------------------------------
# Agent Roles
# ---------------------------------------------------------------------------

class TaskExecutor:
    def __init__(self, backend, base_prompt: str):
        self.backend = backend
        self.base_prompt = base_prompt

    def run(self, refined_prompt: Optional[str] = None) -> Tuple[str, str]:
        prompt = refined_prompt if refined_prompt else self.base_prompt
        # Room for a full deliverable; truncation guarantees a PARTIAL verdict
        response = self.backend.complete(prompt, max_tokens=4096)
        return prompt, response

class Judge:
    def __init__(self, backend):
        self.backend = backend

    def evaluate(self, task_name: str, prompt: str, response: str) -> Tuple[str, str, str]:
        """Evaluates the response using the backend model."""
        judge_prompt = (
            f"Task: {task_name}\n"
            f"Response: {response}\n\n"
            "Evaluate if the response is complete and correct. "
            "Return exactly one of these formats:\n"
            "PASS | [reason]\n"
            "PARTIAL | [reason]\n"
            "FAIL | [reason]"
        )

        # Generous budget: reasoning models spend tokens thinking before the verdict line
        verdict = self.backend.complete(judge_prompt, max_tokens=2000)

        # Search line-wise: real models sometimes preface the verdict with prose
        match = re.search(r"^(PASS|PARTIAL|FAIL)\s*\|\s*(.*)$", verdict.strip(), re.IGNORECASE | re.MULTILINE)
        if match:
            outcome = match.group(1).upper()
            reason = match.group(2).strip()
        else:
            # Fallback if the model doesn't follow the format perfectly
            outcome = "FAIL"
            reason = f"Malformed verdict: '{verdict}'"

        # Refined prompt logic (very simple for the demo)
        refined_prompt = ""
        if outcome != "PASS":
            refined_prompt = prompt + f" (Refinement: {reason})"

        return outcome, reason, refined_prompt

# ---------------------------------------------------------------------------
# Autonomous Loop Orchestrator
# ---------------------------------------------------------------------------

class AutonomousLoop:
    def __init__(self, backend, ledger: LearningLedger, task_name: str, base_prompt: str):
        self.ledger = ledger
        self.task_name = task_name
        self.base_prompt = base_prompt
        self.executor = TaskExecutor(backend, base_prompt)
        self.judge = Judge(backend)

    def run(self, max_iterations: int = 3):
        print(f"🚀 Starting Autonomous Loop for: {self.task_name}")
        print(f"📝 Ledger: {self.ledger.path}")
        print("-" * 40)

        for i in range(1, max_iterations + 1):
            print(f"🔄 Iteration {i}/{max_iterations}...")

            # 1. Sensing
            last_lesson = self.ledger.get_last_lesson(self.task_name)
            current_prompt = self.base_prompt
            if last_lesson and last_lesson["outcome"] in ["FAIL", "PARTIAL"]:
                print(f"🧠 Applying lesson from previous attempt: {last_lesson['lesson']}")
                current_prompt = last_lesson["refined_prompt"]
            else:
                print("🔍 No relevant previous lessons found. Using base prompt.")

            # 2. Execution
            print(f"🛠️  Executing task with prompt: '{current_prompt}'")
            prompt_used, response = self.executor.run(current_prompt)
            print(f"📝 Response: {response}")

            # 3. Evaluation
            print(f"⚖️  Judging output...")
            outcome, lesson, refined_prompt = self.judge.evaluate(self.task_name, prompt_used, response)
            print(f"📊 Result: {outcome} | Lesson: {lesson}")

            # 4. Learning
            self.ledger.append_entry(
                task_name=self.task_name,
                attempt=i,
                prompt=prompt_used,
                outcome=outcome,
                lesson=lesson,
                refined_prompt=refined_prompt
            )

            if outcome == "PASS":
                print(f"✅ SUCCESS! Task converged in {i} iterations.")
                print(f"✨ Final Response:\n{response}")
                return

            print("⚠️  Iteration failed or was partial. Retrying...")
            print("-" * 40)

        print(f"❌ Failed to converge after {max_iterations} iterations.")

# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Setup
    backend_name = os.environ.get("CITY_WORKS_BACKEND", "omniroute")
    print(f"🔌 Backend: {backend_name}")
    backend = make_backend(backend_name)

    ledger_path = Path(__file__).resolve().parent / ".claude" / "learning" / "ledger.md"
    ledger = LearningLedger(ledger_path)

    # 2. Define Task
    task_name = "Water Treatment Maintenance Schedule"
    base_prompt = "Generate a detailed maintenance schedule for a municipal water treatment plant."

    # 3. Run Loop
    loop = AutonomousLoop(backend, ledger, task_name, base_prompt)
    loop.run(max_iterations=3)
