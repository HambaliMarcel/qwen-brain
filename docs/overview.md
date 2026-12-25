# Overview

Last updated: 25 December 2026

## What this is

A voice assistant whose ears and brain both run on one Windows PC. Speech recognition comes from [qwen3-asr-stream](https://github.com/HambaliMarcel/qwen3-asr-stream), the answers from a chat model in llama.cpp. This repo is the part in between: it decides when you have finished a sentence, asks the model, shows and speaks the answer, and stops when you interrupt.

## How it works

```
microphone
  -> qwen3-asr-stream          its own llama-server on port 9999
  -> live text on port 18765   one JSON object per line
  -> qwen_brain listen         turns, answers, speech, history
  -> chat model                a second llama-server on port 8080
```

1. **Live text.** The recognition publishes what it hears while you speak, how long the current pause is, and the final sentence.
2. **Draft.** When a sentence looks complete and it has been quiet for about 0.8 seconds, the model starts on an answer. Nothing is shown or spoken yet.
3. **Turn.** The final sentence, or a pause of about 1.8 seconds, ends the turn. If it is still the same sentence, the draft becomes the answer. Otherwise it is thrown away and the model is asked again. Fragments of one to three words are held and joined with what follows.
4. **Answer.** The reply is shown as it arrives and read aloud sentence by sentence. The next sentence is made while one plays.
5. **Interruption.** New speech cancels the request at the model server and stops the voice.

### Its own voice

Without headphones the microphone hears the reply. A line that mostly repeats the words being spoken is ignored. Words such as "stop", "wait" or "tunggu" always interrupt, unless the voice has just said them inside a longer line. Headphones avoid the problem.

### Loops

Speech recognition can get stuck on sung or noisy input and repeat a few words for a long time. Such a line is never sent to the model.

### Memory

The last three to five turns go to the model with each question. Old turns are dropped two at a time, which lets llama.cpp reuse most of what it has already read. With `--resume`, the newest turns of a saved conversation that fit are loaded first.

## Files

| Path | Content |
| --- | --- |
| `qwen_brain/session.py` | When a turn starts, ends and is interrupted |
| `qwen_brain/events.py` | Rules about text: complete sentences, fragments, repeats, loops |
| `qwen_brain/llm.py`, `hermes.py` | The two backends |
| `qwen_brain/tts.py`, `speech_text.py`, `echo.py` | Speaking, cutting into sentences, recognising its own voice |
| `qwen_brain/history.py` | Saved conversations |
| `qwen_brain/doctor.py` | The checks |
| `qwen_brain/server.py`, `config.py` | Starting llama-server, settings |
| `scripts/` | What `Start.bat` and `Stop.bat` run |

## Privacy and safety

- Everything stays on this PC. llama-server listens on 127.0.0.1; another address needs `--allow-lan`, because it has no password.
- Conversations are saved as text in `%LOCALAPPDATA%\qwen-brain\conversations`. Sound is never saved.
- The Hermes key is only sent to this PC, unless `--allow-lan` is given.
- `Stop.bat` ends a process only when its command line shows that it belongs to this project.

## Limits

- Windows only: the dashboard, the start scripts and the speech playback use Windows features.
- The rule that recognises its own voice works on words. If the recognition writes a number differently from the way it was spoken, the brain can answer itself.
- Speech needs a Windows voice for the language of the reply. Without one, the default voice reads it.
- An interruption takes effect with the first recognised words, not with the first sound.
