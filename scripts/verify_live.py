# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Live check and demo run for pipecat-gmicloud-vision.

Draws a red circle and a blue square, asks the model to name both
shapes and colours, and prints the model, the question, the streamed
answer, time to first text, and total time. One live vision request
is spent per run.

Usage:
    GMI_CLOUD_LIVE=1 python3 scripts/verify_live.py
    GMI_CLOUD_LIVE=1 python3 scripts/verify_live.py Qwen/Qwen3.8-27B
"""

import asyncio
import os
import sys
import time

import aiohttp
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

from live_key import resolve_live_api_key
from pipecat.frames.frames import (
    EndFrame,
    UserImageRawFrame,
    VisionFullResponseEndFrame,
    VisionTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from pipecat_gmicloud_vision import GmicloudVisionService

QUESTION = "Name every shape and its colour in this image. Answer in one sentence."


class _CollectSink(FrameProcessor):
    def __init__(self, answers, finished, first_text):
        super().__init__()
        self._answers = answers
        self._finished = finished
        self._first_text = first_text

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VisionTextFrame):
            if not self._answers:
                self._first_text.append(time.time())
            self._answers.append(frame.text)
            print(frame.text, end="", flush=True)
        if isinstance(frame, VisionFullResponseEndFrame):
            self._finished.set()
        await self.push_frame(frame, direction)


def _demo_frame():
    image = Image.new("RGB", (480, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 70, 200, 230), fill="red")
    draw.rectangle((280, 70, 420, 230), fill="blue")
    return UserImageRawFrame(
        image=image.tobytes(),
        size=image.size,
        format="RGB",
        text=QUESTION,
    )


async def main():
    if os.environ.get("GMI_CLOUD_LIVE") != "1":
        raise SystemExit("Set GMI_CLOUD_LIVE=1 to spend one live vision request.")
    api_key = resolve_live_api_key()
    if not api_key:
        raise SystemExit("no live GMI Cloud key available")
    model = sys.argv[1] if len(sys.argv) > 1 else None
    settings = GmicloudVisionService.Settings(model=model) if model else None

    answers = []
    errors = []
    first_text = []
    finished = asyncio.Event()
    async with aiohttp.ClientSession(trust_env=True) as session:
        vision = GmicloudVisionService(
            api_key=api_key, aiohttp_session=session, settings=settings
        )
        print(f"Model: {vision._settings.model}")
        print(f"Question: {QUESTION}")
        print("Answer: ", end="", flush=True)
        worker = PipelineWorker(
            Pipeline([vision, _CollectSink(answers, finished, first_text)]),
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner()
        await runner.add_workers(worker)
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def _on_pipeline_started(worker, frame):
            started.set()

        @worker.event_handler("on_pipeline_error")
        async def _on_pipeline_error(worker, frame):
            errors.append(frame)
            finished.set()

        t0 = time.time()

        async def drive():
            await started.wait()
            try:
                await worker.queue_frame(_demo_frame())
                await asyncio.wait_for(finished.wait(), timeout=120)
            finally:
                await worker.queue_frame(EndFrame())

        task = asyncio.create_task(drive())
        await runner.run()
        await asyncio.wait_for(task, timeout=180)
    elapsed = time.time() - t0
    print()
    if errors:
        raise SystemExit(f"vision request failed: {errors[0].error}")
    answer = "".join(answers).strip()
    if not answer:
        raise SystemExit("no answer text arrived from the live model")
    first = first_text[0] - t0 if first_text else elapsed
    print(f"OK: first text {first:.1f}s, total {elapsed:.1f}s")
    print(f"OK: answer {answer!r}")


if __name__ == "__main__":
    asyncio.run(main())
