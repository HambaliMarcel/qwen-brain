# Changelog

## 25 December 2026

### Added

- Speech output with `--tts windows` or `--tts http`, sentence by sentence.
- Interruptions stop the voice as well, and the brain ignores its own voice in the microphone.
- Saved conversations, `history`, `--resume` and `--no-save`.
- `doctor`, which checks what `listen` needs and says how to fix it.
- `.env` is read by the program and by `Start.bat` and `Stop.bat`.
- `llama-server` is found on PATH.
- `--allow-lan`. Without it, nothing listens on or sends to another computer.

### Changed

- The model server is always started by the program, so its options are defined in one place. `scripts/start-brain-server.ps1` and `scripts/listen.ps1` are gone.
- `Stop.bat` ends only the processes of this project.
- Python 3.11 is the oldest version that works.

### Fixed

- A relative path for the model or for `llama-server` did not work, because the server starts in its own folder.
- A dropped connection in the middle of an answer was taken for a finished answer.
- A malformed message from the recognition ended the program.
- An interrupted answer could keep the model busy, or be shown again.
- A draft without text could leave the dashboard on THINKING.
- The settings in `.env.example` had no effect.
