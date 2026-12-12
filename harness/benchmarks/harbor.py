"""Out-of-container Harbor agent for the AI4Sci-Bench runner."""
import math
import shlex
from pathlib import Path

import yaml
from harbor.agents.base import BaseAgent

from harness.benchmarks.workspace import solve
from harness.core.llm import LLMClient


class ResearchHarness(BaseAgent):
    @staticmethod
    def name():
        return "goofy04-research-harness"

    def version(self):
        return "1"

    def __init__(self, *args, config_path, steps=80, seconds=7200, **kwargs):
        super().__init__(*args, **kwargs)
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.client = LLMClient.from_config(config)
        self.seconds = float(seconds)
        self.steps = int(steps)
        if self.model_name and self.model_name != self.client.model:
            raise ValueError("Harbor model and configured harness model differ")

    async def setup(self, environment):
        # Images are prepared and versioned by the benchmark.
        return None

    async def run(self, instruction, environment, context):
        async def execute(code, timeout):
            result = await environment.exec(
                command="python3 -u -c " + shlex.quote(code),
                timeout_sec=max(1, math.ceil(timeout)),
            )
            output = (result.stdout or "") + "\n" + (result.stderr or "")
            return result.return_code == 0, f"Python exit {result.return_code}:\n{output[-16000:]}"

        async def check():
            result = await environment.exec(
                command="find /workspace/submission -type f -size +0c -print -quit", timeout_sec=10,
            )
            if result.return_code or not (result.stdout or "").strip():
                return "The submission directory contains no nonempty files."
            return ""

        summary = await solve(self.client, instruction, execute, check,
                              steps=self.steps, seconds=self.seconds)
        context.metadata = {**(context.metadata or {}), "model": self.client.model,
                            "protocol": self.client.protocol, "summary": summary}
