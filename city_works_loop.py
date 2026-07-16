import sys
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Mocking transformers/tokenizers to bypass version conflicts in this environment
# ---------------------------------------------------------------------------
import types

def mock_tokenizer(model_id):
    mock = MagicMock()
    # Simulate a small vocab
    mock.vocab_size = 1000
    # encode/decode with dummy logic
    def encode(text, add_special_tokens=False):
        return [ord(c) % 1000 for c in text]
    def decode(ids, skip_special_tokens=True):
        return "".join([chr(i) for i in ids])
    mock.encode.side_effect = encode
    mock.decode.side_effect = decode
    return mock

# Create fake modules and register them before anything imports the real ones
fake_transformers = types.ModuleType("transformers")
fake_transformers.AutoTokenizer = MagicMock()
# MythosTokenizer calls AutoTokenizer.from_pretrained(model_id), not AutoTokenizer(model_id)
fake_transformers.AutoTokenizer.from_pretrained = MagicMock(side_effect=mock_tokenizer)
fake_tokenizers = types.ModuleType("tokenizers")
sys.modules["transformers"] = fake_transformers
sys.modules["tokenizers"] = fake_tokenizers

# ---------------------------------------------------------------------------
# Real Implementation
# ---------------------------------------------------------------------------

import torch
import os
import datetime
import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from open_mythos.main import OpenMythos, MythosConfig
from open_mythos.tokenizer import MythosTokenizer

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
            return m.group(1).strip() if m else None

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
    def __init__(self, model: OpenMythos, tokenizer: MythosTokenizer, base_prompt: str):
        self.model = model
        self.tokenizer = tokenizer
        self.base_prompt = base_prompt

    def run(self, refined_prompt: Optional[str] = None) -> Tuple[str, str]:
        prompt = refined_prompt if refined_prompt else self.base_prompt

        # Tokenize input
        ids = torch.tensor([self.tokenizer.encode(prompt)], device=self.model.embed.weight.device, dtype=torch.long)
        print(f"DEBUG: prompt='{prompt}', ids_shape={ids.shape}, ids_len={ids.shape[1]}")

        # Generate
        with torch.no_grad():
            out_ids = self.model.generate(ids, max_new_tokens=128, n_loops=4)

        response = self.tokenizer.decode(out_ids[0].tolist())
        return prompt, response

class Judge:
    def __init__(self, model: OpenMythos, tokenizer: MythosTokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def evaluate(self, task_name: str, prompt: str, response: str) -> Tuple[str, str, str]:
        """
        Evaluates the response using the model itself.
        """
        judge_prompt = (
            f"Task: {task_name}\n"
            f"Response: {response}\n\n"
            "Evaluate if the response is complete and correct. "
            "Return exactly one of these formats:\n"
            "PASS | [reason]\n"
            "PARTIAL | [reason]\n"
            "FAIL | [reason]"
        )

        # Tokenize input
        ids = torch.tensor([self.tokenizer.encode(judge_prompt)], device=self.model.embed.weight.device, dtype=torch.long)

        # Generate
        with torch.no_grad():
            out_ids = self.model.generate(ids, max_new_tokens=50)

        verdict = self.tokenizer.decode(out_ids[0].tolist())

        # Parsing: "PASS | reason"
        match = re.match(r"(PASS|PARTIAL|FAIL)\s*\|\s*(.*)", verdict.strip(), re.IGNORECASE)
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
    def __init__(self, model: OpenMythos, tokenizer: MythosTokenizer, ledger: LearningLedger, task_name: str, base_prompt: str):
        self.model = model
        self.tokenizer = tokenizer
        self.ledger = ledger
        self.task_name = task_name
        self.base_prompt = base_prompt
        self.executor = TaskExecutor(model, tokenizer, base_prompt)
        self.judge = Judge(model, tokenizer)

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
    # Using small config for fast local execution
    cfg = MythosConfig(
        vocab_size=1000,
        dim=256,
        n_heads=8,
        max_loop_iters=4,
        prelude_layers=1,
        coda_layers=1
    )
    model = OpenMythos(cfg)
    tokenizer = MythosTokenizer()

    ledger_path = Path(__file__).resolve().parent / ".claude" / "learning" / "ledger.md"
    ledger = LearningLedger(ledger_path)

    # 2. Define Task
    task_name = "Water Treatment Maintenance Schedule"
    base_prompt = "Generate a detailed maintenance schedule for a municipal water treatment plant."

    # 3. Run Loop
    loop = AutonomousLoop(model, tokenizer, ledger, task_name, base_prompt)
    loop.run(max_iterations=3)
