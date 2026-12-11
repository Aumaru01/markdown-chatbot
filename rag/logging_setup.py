"""Logging: console + one log file per day in logs/ (logs/YYYY-MM-DD.log), keep N days.

  setup_logging(cfg)          # call once at program start (app.py / backend.py / frontend.py / cli.py)
"""
import logging
import os
import re
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DAY_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.log$")


class DailyFileHandler(logging.Handler):
    """Writes to <dir>/<YYYY-MM-DD>.log, switches file when the date changes and deletes
    files older than `retention_days` (at start and at every day switch)."""

    def __init__(self, log_dir: str, retention_days: int = 7, encoding: str = "utf-8"):
        super().__init__()
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.encoding = encoding
        self._day: date | None = None
        self._stream = None
        self._lock = threading.RLock()
        self._open(date.today())

    def _open(self, day: date) -> None:
        if self._stream:
            self._stream.close()
        self._day = day
        self._stream = open(self.dir / f"{day.isoformat()}.log", "a", encoding=self.encoding)
        self.cleanup()

    def cleanup(self) -> None:
        """Delete day files older than retention_days (today counts as day 1)."""
        oldest_kept = date.today() - timedelta(days=self.retention_days - 1)
        for p in self.dir.glob("*.log"):
            m = _DAY_FILE.match(p.name)
            if not m:
                continue
            try:
                if datetime.strptime(m.group(1), "%Y-%m-%d").date() < oldest_kept:
                    p.unlink()
            except (ValueError, OSError):
                pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            with self._lock:
                today = date.fromtimestamp(record.created)
                # reopen if the date changed, or if a library closed us behind our back
                # (logging.config.dictConfig() / logging.shutdown() closes every handler,
                # even ones still attached to the root logger)
                if today != self._day or self._stream is None:
                    self._open(today)
                self._stream.write(msg + "\n")
                self._stream.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        with self._lock:
            if self._stream:
                self._stream.close()
                self._stream = None
        super().close()


def setup_logging(cfg: dict, console_level: str | None = None) -> None:
    lc = cfg.get("logging", {}) or {}
    level = getattr(logging, str(lc.get("level", "INFO")).upper(), logging.INFO)
    fmt = logging.Formatter(FORMAT)

    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):  # avoid duplicates if called twice
        root.removeHandler(h)

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console.setLevel(getattr(logging, console_level.upper()) if console_level else level)
    root.addHandler(console)

    if lc.get("dir"):
        fh = DailyFileHandler(lc["dir"], int(lc.get("retention_days", 7)))
        fh.setFormatter(fmt)
        root.addHandler(fh)

    # let vLLM log through the root logger (-> files) instead of its own stdout handler
    os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")
    # quieter third-party noise
    for name in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)
