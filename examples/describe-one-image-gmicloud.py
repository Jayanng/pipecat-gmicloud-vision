# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Ask GMI Cloud one question about one image through Pipecat.

Usage:
    export GMI_CLOUD_API_KEY="your-gmi-cloud-api-key"
    python3 examples/describe-one-image-gmicloud.py
    python3 examples/describe-one-image-gmicloud.py photo.jpg "What colour is the car?"

With no arguments it draws a red circle on a white background and
asks the default model what shape and colour it sees.
"""

import asyncio
import os
import sys

import aiohttp
from PIL import Image, ImageDraw, ImageOps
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


class _CollectSink(FrameProcessor):
    def __init__(self, answers, finished):
        super().__init__()
        self._answers = answers
        self._finished = finished

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VisionTextFrame):
            self._answers.append(frame.text)
            print(frame.text, end="", flush=True)
        if isinstance(frame, VisionFullResponseEndFrame):
            self._finished.set()
        await self.push_frame(frame, direction)


def _load_frame(argv):
    if len(argv) > 3:
        raise SystemExit(
            "Usage: describe-one-image-gmicloud.py [image-path] [question]"
        )
    if len(argv) > 1:
        with Image.open(argv[1]) as opened:
            if opened.width * opened.height > 40_000_000:
                raise SystemExit("Image is larger than 40 megapixels.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
        question = argv[2] if len(argv) > 2 else "Describe this image."
    else:
        image = Image.new("RGB", (320, 240), "white")
        ImageDraw.Draw(image).ellipse((90, 40, 230, 200), fill="red")
        question = "What shape and colour do you see? Answer in one sentence."
    return UserImageRawFrame(
        image=image.tobytes(),
        size=image.size,
        format="RGB",
        text=question,
    )


async def main():
    api_key = os.environ.get("GMI_CLOUD_API_KEY")
    if not api_key:
        raise SystemExit("Set GMI_CLOUD_API_KEY to your GMI Cloud API key.")
    frame = _load_frame(sys.argv)
    answers = []
    errors = []
    finished = asyncio.Event()
    async with aiohttp.ClientSession(trust_env=True) as session:
        vision = GmicloudVisionService(api_key=api_key, aiohttp_session=session)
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

        # Error frames travel upstream to the worker, not downstream
        # to the sink, so collect them here or a failed request
        # would wait for the full timeout.
        @worker.event_handler("on_pipeline_error")
        async def _on_pipeline_error(worker, frame):
            errors.append(frame)
            finished.set()

        async def drive():
            await started.wait()
            try:
                await worker.queue_frame(frame)
                await asyncio.wait_for(finished.wait(), timeout=120)
            finally:
                await worker.queue_frame(EndFrame())

        task = asyncio.create_task(drive())
        await runner.run()
        await asyncio.wait_for(task, timeout=180)
    print()
    if errors:
        raise SystemExit(f"Vision request failed: {errors[0].error}")
    if not "".join(answers).strip():
        raise SystemExit("Vision request finished without an answer.")


if __name__ == "__main__":
    asyncio.run(main())
