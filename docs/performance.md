# Performance

Last updated: 25 December 2026

Two models share one GPU: the recognition uses about 2.3 GB of video memory and a 27B chat model about 10 GB. Measured on a card with 16 GB, a casual answer took 0.7 to 1.5 seconds from the request to its last word, at 20 to 26 tokens per second.

## What keeps it fast

- **The draft.** The model starts in the first pause of about 0.8 seconds and does not wait for the final sentence.
- **Short answers.** A casual reply gets 48 tokens. A request for detail, or a long question, gets 384.
- **A warm start.** The system prompt is read once at the start, so the first answer does not wait for it.
- **A stable prompt.** Old turns are dropped two at a time. Dropping one per question changes the start of the prompt every time, and llama.cpp then reads all of it again.
- **Speculative decoding.** Models with MTP layers predict two tokens ahead.
- **Real cancelling.** An interrupted answer closes its connection, so the server is free for the next one.
- **One decode at a time in the recognition.** `Start.bat` turns off its second, slower pass, which would compete with the chat model.

## Video memory

When the two models and the other programs need more than the card has, Windows moves parts of them to main memory. The chat model then drops to about 8 tokens per second and needs 7 to 10 seconds for the first word. Close programs that use the GPU, browsers first. If that is not enough, set `QWEN_ASR_MMPROJ_CPU=1`: it frees about 900 MB, and each step of the recognition takes 0.5 seconds where it took 0.13.

Moving layers of the 27B model to the CPU saves memory too, but leaves only 2 to 4 tokens per second.

## Disk

Both servers load their model into memory and do not map the file. With a mapped file, Windows drops parts of it and reads them again from the disk during a conversation.

## Quantisation of the recognition

Use the `Q4_K_M` file of Qwen3-ASR. The older `Q4_0` file gets stuck in repeats more often on singing.
