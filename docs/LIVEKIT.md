# Hurston-1 in LiveKit Agents

[LiveKit Agents](https://github.com/livekit/agents) can use any speech server that speaks OpenAI's
`/v1/audio/speech` API, and `serve.py` in this repo is one. There is nothing to install beyond LiveKit's own OpenAI
plugin: run the server on your GPU, point the plugin at it, and your agent talks in Southern American, Nigerian,
West, East or Southern African English.

Tested with `livekit-agents` 1.9.6 and `livekit-plugins-openai` 1.9.6.

## 1. Run the Hurston-1 server

```bash
git clone https://github.com/Destined-AI/hurston-1 && cd hurston-1
pip install -r requirements.txt -r requirements-serve.txt
hf auth login                 # once: accept the terms on huggingface.co/destined/hurston-1 first
python serve.py               # listens on http://0.0.0.0:8890/v1
```

Options and a quick check with `curl` are in [DOGRAH.md](DOGRAH.md#1-run-the-hurston-1-server).

## 2. Use it as the agent's voice

```bash
pip install livekit-agents livekit-plugins-openai
```

```python
from livekit.agents import AgentSession
from livekit.plugins import openai

hurston = openai.TTS(
    base_url="http://localhost:8890/v1",   # where serve.py runs
    api_key="none",                        # or the key you gave serve.py with --api-key
    model="hurston-1",
    voice="southern-female",               # any name from the list below
    response_format="pcm",                 # raw 24 kHz audio, no decoding step
)

session = AgentSession(
    stt=...,      # your speech-to-text
    llm=...,      # your language model
    tts=hurston,
)
```

To hear it without building an agent:

```python
import asyncio, wave
from livekit.plugins import openai

async def main():
    tts = openai.TTS(base_url="http://localhost:8890/v1", api_key="none",
                     model="hurston-1", voice="nigerian-male", response_format="pcm")
    frames = [ev.frame async for ev in tts.synthesize("Hey there, thanks for calling. How can I help you today?")]
    with wave.open("hello.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(frames[0].sample_rate)
        w.writeframes(b"".join(bytes(f.data) for f in frames))
    await tts.aclose()

asyncio.run(main())
```

On one RTX PRO 6000 the first audio reached the plugin about 0.2 s after the request, and speech was generated
about twice as fast as real time.

The plugin logs `TTS did not provide a request ID` for each request. It is harmless.

## Voices

`GET /v1/audio/voices` lists them. Each accent comes as `-female`, `-male`, `-female-older` and `-male-older`:
`southern`, `american`, `nigerian`, `yoruba`, `igbo`, `west-african`, `east-african`, `swahili`,
`southern-african`. So `igbo-male-older` is an older man with a Nigerian (Igbo) English accent.

Instead of a name, `voice` can be a full Hurston description, in the order the model was trained on:

```
Male, middle-aged, Nigerian (Igbo) English accent, clear conversational voice, measured pacing
```

## Know before you ship

- **The voice can change between sentences.** Hurston-1 makes a fresh voice for every request that fits the
  description, and the agent sends each sentence as its own request. Within one call you will hear the same accent
  and gender, but not always the same person. Consistent voices are planned for a later release.
- Names, dates and amounts are the weakest content; test your prompts and listen.
- The `clear conversational voice` style is the most intelligible. All preset voices use it.
- English only, no child voices. Every voice is synthetic; there is no voice cloning.
- An agent running in LiveKit Cloud needs the server on a public HTTPS address. Put it behind a reverse proxy or
  tunnel and start it with `--api-key`.
