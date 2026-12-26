# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Live tests for GmicloudVisionService against the real GMI Cloud API.

Runs only when ``GMI_CLOUD_LIVE=1`` is set. Each test spends one
vision request on the live API. The key is resolved by
``tests/live_key.py`` and is never printed.
"""

import asyncio
import os

import aiohttp
import pytest
from live_key import resolve_live_api_key
from PIL import Image, ImageDraw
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

pytestmark = pytest.mark.skipif(
    os.environ.get("GMI_CLOUD_LIVE") != "1",
    reason="live tests need GMI_CLOUD_LIVE=1",
)

QUESTION = "What shape and colour do you see? Answer in one sentence."


class _CollectSink(FrameProcessor):
    def __init__(self, answers, finished):
        super().__init__()
        self._answers = answers
        self._finished = finished

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VisionTextFrame):
            self._answers.append(frame.text)
        if isinstance(frame, VisionFullResponseEndFrame):
            self._finished.set()
        await self.push_frame(frame, direction)


def _demo_frame():
    image = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(image).ellipse((90, 40, 230, 200), fill="red")
    return UserImageRawFrame(
        image=image.tobytes(),
        size=image.size,
        format="RGB",
        text=QUESTION,
    )


async def _run_live_pipeline(api_key, model=None):
    answers = []
    errors = []
    finished = asyncio.Event()
    async with aiohttp.ClientSession(trust_env=True) as session:
        settings = GmicloudVisionService.Settings(model=model) if model else None
        vision = GmicloudVisionService(
            api_key=api_key, aiohttp_session=session, settings=settings
        )
        worker = PipelineWorker(
            Pipeline([vision, _CollectSink(answers, finished)]),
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
    assert not errors, f"vision request failed: {errors[0].error}"
    return "".join(answers).strip()


@pytest.mark.asyncio
async def test_live_default_model_answers():
    """Default model answers a question about a real image frame."""
    api_key = resolve_live_api_key()
    assert api_key, "no live GMI Cloud key available"
    answer = await _run_live_pipeline(api_key)
    assert answer, "no answer text arrived from the live model"
    print(f"\nLIVE default-model answer: {answer!r}")


@pytest.mark.asyncio
async def test_live_second_model_answers():
    """A second documented image-input model also answers."""
    api_key = resolve_live_api_key()
    assert api_key, "no live GMI Cloud key available"
    answer = await _run_live_pipeline(api_key, model="Qwen/Qwen3.8-27B")
    assert answer, "no answer text arrived from the live second model"
    print(f"\nLIVE second-model answer: model=Qwen/Qwen3.8-27B {answer!r}")
