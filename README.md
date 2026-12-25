# Qwen Brain

Talk to a large language model that runs on your own PC. Qwen Brain listens to the microphone, starts on its answer in the first pause, and shows or speaks it once you have finished. No cloud and no API key.

- **Fast answers.** A hidden draft starts in the first short pause and only appears when your sentence is really over.
- **Interruptions.** Start talking and the answer stops. The brain does not take its own voice for yours.
- **Speech.** Replies can be read aloud by the voices of Windows, or by any local speech server that returns WAV.
- **Many languages.** Qwen3-ASR hears 30 of them, and one conversation can mix several.
- **Saved conversations.** List, read, delete or continue them.
- **Room noise stays out.** A cough or music is shown in the status line and never starts an answer.
- **Tools, if you want them.** `--backend hermes` hands your words to a Hermes Agent gateway.

## Quick start

You need Windows 10 or 11, Python 3.12, a GPU with 16 GB of memory, [llama.cpp](https://github.com/ggml-org/llama.cpp/releases), and two models in GGUF format: Qwen3-ASR 1.7B with its projector, and a chat model such as Qwen3.8 27B.

```powershell
git clone https://github.com/HambaliMarcel/qwen3-asr-stream
git clone https://github.com/HambaliMarcel/qwen-brain
python -m pip install -r qwen3-asr-stream/requirements.txt
cd qwen-brain
copy .env.example .env
```

Put the paths of llama.cpp and your models into `.env`, then:

```powershell
.\Start.bat
```

It starts both model servers, the speech recognition and the dashboard. `.\Stop.bat` ends them. When something is missing, `python -m qwen_brain doctor` says what and how to fix it.

## Commands

| Command | What it does |
| --- | --- |
| `python -m qwen_brain listen` | Answer what the microphone hears |
| `python -m qwen_brain chat` | Type instead of talking |
| `python -m qwen_brain history` | List conversations; add an ID to read one, `--delete` to remove it |
| `python -m qwen_brain doctor` | Check what `listen` needs |
| `python -m qwen_brain serve` | Start only the server of the chat model |

`listen` and `chat` take `--tts windows` to speak, `--resume` to continue the last conversation and `--no-save` to keep nothing.

## Development

There are no dependencies outside the Python standard library. The tests need no GPU, microphone or network:

```powershell
python -m unittest discover -s tests
```

Work happens on `development`.

## Documentation

- [Overview](docs/overview.md): how a spoken sentence becomes an answer, and where the limits are
- [Settings](docs/settings.md): every option and environment variable
- [Performance](docs/performance.md): what keeps it fast on 16 GB of video memory
- [Roadmap](docs/roadmap.md)
- [Changelog](CHANGELOG.md)
