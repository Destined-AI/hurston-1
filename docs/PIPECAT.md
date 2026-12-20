# Hurston-1 in Pipecat

[Pipecat](https://github.com/pipecat-ai/pipecat) pipelines can speak with Hurston-1 through a small TTS service
in this repo, [`examples/pipecat_hurston_tts.py`](../examples/pipecat_hurston_tts.py). It talks to `serve.py`
running on your own GPU, so your agent gets Southern American, Nigerian, West, East or Southern African English.

Tested with `pipecat-ai` 1.19.0.

Why a separate file: Pipecat's own `OpenAITTSService` only accepts OpenAI's voice names, and Pipecat has marked it
for removal. This service has no such limit and needs nothing beyond `pipecat-ai` itself.

## 1. Run the Hurston-1 server

```bash
git clone https://github.com/Destined-AI/hurston-1 && cd hurston-1
pip install -r requirements.txt -r requirements-serve.txt
hf auth login                 # once: accept the terms on huggingface.co/destined/hurston-1 first
python serve.py               # listens on http://0.0.0.0:8890/v1
```

Options and a quick check with `curl` are in [DOGRAH.md](DOGRAH.md#1-run-the-hurston-1-server).

## 2. Add the service to your pipeline

Copy `examples/pipecat_hurston_tts.py` into your project, then:

```python
from pipecat_hurston_tts import HurstonTTSService

tts = HurstonTTSService(
    base_url="http://localhost:8890/v1",   # where serve.py runs
    voice="southern-female",               # any name from the list below
    # api_key="...",                       # only if serve.py was started with --api-key
)

pipeline = Pipeline([
    transport.input(),
    stt,
    context_aggregator.user(),
    llm,
    tts,
    transport.output(),
    context_aggregator.assistant(),
])
```

The service sends each sentence to the server and streams the audio back as it is generated (raw 24 kHz, 16-bit,
mono). Pipecat resamples it for your transport, including phone calls.

On one RTX PRO 6000 the first audio reached the pipeline about 0.2 s after the request once warm, and speech was
generated about twice as fast as real time.

## Voices

`GET /v1/audio/voices` lists them. Each accent comes as `-female`, `-male`, `-female-older` and `-male-older`:
`southern`, `american`, `nigerian`, `yoruba`, `igbo`, `west-african`, `east-african`, `swahili`,
`southern-african`. So `igbo-male-older` is an older man with a Nigerian (Igbo) English accent.

Instead of a name, `voice` can be a full Hurston description, in the order the model was trained on:

```
Male, middle-aged, Nigerian (Igbo) English accent, clear conversational voice, measured pacing
```

`speed` picks one of the trained pace labels instead of time-stretching the audio: below 0.8 is slow, 0.8-0.95
measured, 0.95-1.15 natural, above 1.15 fast.

## Know before you ship

- **The voice can change between sentences.** Hurston-1 makes a fresh voice for every request that fits the
  description, and Pipecat sends each sentence as its own request. Within one call you will hear the same accent
  and gender, but not always the same person. Consistent voices are planned for a later release.
- Names, dates and amounts are the weakest content; test your prompts and listen.
- The `clear conversational voice` style is the most intelligible. All preset voices use it.
- English only, no child voices. Every voice is synthetic; there is no voice cloning.
- With a wrong or missing API key the server refuses the request and the agent stays silent. Pipecat logs that the
  speech step completed with no audio.
