"""TCP JSONL subscriber for the STT bus. Stdlib only, TCP_NODELAY."""

from __future__ import annotations

import socket
import threading
import time
from typing import Callable, Iterator, Optional

from .events import SttEvent, parse_event

# A producer that never sends a newline must not grow the buffer forever.
MAX_LINE_BYTES = 1 << 20


class SttBusClient:
    """Consumer-side bus. Reconnects until cancelled."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18765,
        on_status: Optional[Callable[[str], None]] = None,
        on_idle: Optional[Callable[[], None]] = None,
    ):
        self.host = host
        self.port = port
        self.on_status = on_status
        self.on_idle = on_idle
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def iter_events(self) -> Iterator[SttEvent]:
        backoff = 0.2
        while not self._stop.is_set():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(3.0)
                sock.connect((self.host, self.port))
                sock.settimeout(0.25)
                if self.on_status:
                    self.on_status(f"stt bus {self.host}:{self.port}")
                backoff = 0.2
                yield from self._read_lines(sock)
            except OSError as e:
                if self.on_status:
                    self.on_status(f"waiting for STT bus {self.host}:{self.port} ({e})")
                time.sleep(backoff)
                backoff = min(2.0, backoff * 1.6)
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

    def _read_lines(self, sock: socket.socket) -> Iterator[SttEvent]:
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                if self.on_idle:
                    try:
                        self.on_idle()
                    except Exception:
                        pass
                continue
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    data = parse_event(line.decode("utf-8", errors="replace"))
                    if not data:
                        continue
                    event = SttEvent.from_dict(data)
                except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    continue
                yield event
            if len(buf) > MAX_LINE_BYTES:
                return
