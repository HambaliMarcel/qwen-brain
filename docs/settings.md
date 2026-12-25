# Settings

Last updated: 25 December 2026

Settings come from the command line, then from the environment, then from a `.env` file in this folder. `.env.example` lists the common ones.

## Options of `listen` and `chat`

| Option | Meaning |
| --- | --- |
| `--start-server` | Start the model server when it is not running |
| `--tts off`, `windows` or `http` | Read replies aloud |
| `--tts-voice NAME` | A part of the voice name. Without it, a voice for the language of the reply is used |
| `--tts-url URL` | The speech server for `--tts http` |
| `--resume [ID]` | Continue a saved conversation, by default the last one |
| `--no-save` | Do not write the conversation to disk |
| `--backend llm` or `hermes` | Who answers |
| `--allow-lan` | Allow addresses outside this PC |

`python -m qwen_brain listen --help` lists the rest.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLAMA_SERVER` | `llama-server` on PATH, then `C:\AI\llama.cpp\llama-server.exe` | The program |
| `QWEN_BRAIN_MODEL` | `C:\AI\models\Qwen3.8-27B-Uncensored-YMQ-XS-TI.gguf` | The chat model |
| `QWEN_BRAIN_HOST`, `QWEN_BRAIN_PORT` | `127.0.0.1`, `8080` | Its server |
| `QWEN_BRAIN_CTX` | `3072` | Context size in tokens |
| `QWEN_BRAIN_NGL` | `99` | Layers on the GPU |
| `QWEN_BRAIN_KV` | `q4_0` | Type of the key/value cache |
| `QWEN_BRAIN_BATCH`, `QWEN_BRAIN_UBATCH` | `256`, `128` | Batch sizes |
| `QWEN_BRAIN_SPEC_TYPE`, `QWEN_BRAIN_SPEC_DRAFT_N_MAX` | `draft-mtp`, `2` | Speculative decoding. Use `none` for a model without MTP layers |
| `QWEN_BRAIN_FIT` | `0` | `1` lets llama.cpp choose the layers that fit. `QWEN_BRAIN_FIT_TARGET` and `QWEN_BRAIN_FIT_CTX` tune it |
| `QWEN_BRAIN_MAX_TOKENS`, `QWEN_BRAIN_MAX_TOKENS_LONG` | `48`, `384` | Length of a casual and of a detailed answer |
| `QWEN_BRAIN_EAGER_SILENCE` | `0.45` | Seconds of silence before a hidden draft starts. The recognition counts them after a dip of 0.32 seconds, which it ignores |
| `QWEN_BRAIN_USER_NAME` | empty | Your name for the prompt. Empty means "the user" |
| `QWEN_BRAIN_BACKEND` | `llm` | `hermes` sends the words to `HERMES_API` with `HERMES_API_KEY` |
| `QWEN_BRAIN_TTS`, `QWEN_BRAIN_TTS_URL` | `off`, empty | Speech output |
| `QWEN_BRAIN_DATA` | `%LOCALAPPDATA%\qwen-brain\conversations` | Folder of the saved conversations |
| `QWEN_BRAIN_STT_HOST`, `QWEN_BRAIN_STT_PORT` | `127.0.0.1`, `18765` | Where the live text comes from |

`Start.bat` also reads the settings of the recognition:

| Variable | Default | Meaning |
| --- | --- | --- |
| `QWEN_ASR_ROOT` | `..\qwen3-asr-stream` | Folder of that repo |
| `QWEN_ASR_MODELS_DIR` | `C:\AI\models` | Folder of its models |
| `QWEN_ASR_MODEL`, `QWEN_ASR_MMPROJ` | the 1.7B model and its projector in that folder | The files themselves |
| `QWEN_ASR_PORT` | `9999` | Its server |
| `QWEN_ASR_MMPROJ_CPU` | `0` | `1` moves the audio encoder to the CPU |

Options given to `Start.bat` go to the recognition, for example `.\Start.bat --language Indonesian` or `.\Start.bat --device 1`.

## Speech servers

With `--tts http`, a URL that ends in `/v1/audio/speech` gets the request that OpenAI's speech endpoint takes. Any other URL gets `{"text": "..."}`. Both have to answer with a WAV file.

## Hermes

`--backend hermes` sends each spoken line to a running Hermes gateway, which can use tools. To let Hermes think with the same local model, point its `model.base_url` at `http://127.0.0.1:8080/v1`.
