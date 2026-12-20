"""Hurston-1 speech for Pipecat.

A Pipecat TTS service that talks to a Hurston-1 server (serve.py in this repo). Copy this file
into your project; it needs only pipecat-ai itself.

    from pipecat_hurston_tts import HurstonTTSService

    tts = HurstonTTSService(base_url="http://localhost:8890/v1", voice="southern-female")
    pipeline = Pipeline([transport.input(), stt, llm_context, llm, tts, transport.output()])

Setup, voice names and limits: docs/PIPECAT.md
"""
from typing import AsyncGenerator, Optional

import aiohttp
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

HURSTON_SAMPLE_RATE = 24000  # the server sends raw 16-bit mono PCM at 24 kHz


class HurstonTTSService(TTSService):
    """Streams speech from a Hurston-1 server, one request per sentence.

    Args:
        base_url: The server's address ending in /v1, e.g. http://localhost:8890/v1
        voice: A voice name from GET /v1/audio/voices (e.g. "nigerian-male"), or a full
            Hurston description ("Male, middle-aged, Nigerian (Igbo) English accent, ...").
        api_key: Only if the server was started with --api-key.
        speed: Picks a trained pace: below 0.8 slow, 0.8-0.95 measured, 0.95-1.15 natural, above fast.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8890/v1",
        voice: str = "southern-female",
        api_key: Optional[str] = None,
        speed: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            sample_rate=HURSTON_SAMPLE_RATE,
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model="hurston-1", voice=voice, language=None),
            **kwargs,
        )
        self._url = base_url.rstrip("/") + "/audio/speech"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._speed = speed
        self._session: Optional[aiohttp.ClientSession] = None

    def can_generate_metrics(self) -> bool:
        return True

    async def cleanup(self):
        await super().cleanup()
        if self._session and not self._session.closed:
            await self._session.close()

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        body = {
            "model": "hurston-1",
            "voice": self._settings.voice,
            "input": text,
            "response_format": "pcm",
            "speed": self._speed,
        }
        try:
            async with self._session.post(self._url, json=body, headers=self._headers) as r:
                if r.status != 200:
                    yield ErrorFrame(error=f"Hurston-1 server answered {r.status}: {(await r.text())[:200]}")
                    return
                await self.start_tts_usage_metrics(text)
                leftover = b""
                async for chunk in r.content.iter_chunked(self.chunk_size):
                    await self.stop_ttfb_metrics()
                    data = leftover + chunk
                    # 16-bit samples: never hand on half a sample
                    cut = len(data) - (len(data) % 2)
                    data, leftover = data[:cut], data[cut:]
                    if data:
                        yield TTSAudioRawFrame(data, HURSTON_SAMPLE_RATE, 1, context_id=context_id)
        except aiohttp.ClientError as e:
            yield ErrorFrame(error=f"Could not reach the Hurston-1 server at {self._url}: {e}")
