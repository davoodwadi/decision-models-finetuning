"""Lightweight HTML and headless progress bars shared across validation, losses, and training."""

from __future__ import annotations

import html
import sys
import time

PROGRESS_INTERVAL_SEC = 0.5
# Without a notebook frontend (plain Python under Slurm) a bar prints one text line at most this often, plus one on close
HEADLESS_PROGRESS_INTERVAL_SEC = 60.0
PROGRESS_TRACK_STYLE = "background-color: rgba(128, 128, 128, 0.25)"
PROGRESS_FILL_STYLE = "background-color: rgba(0, 160, 0, 0.65)"


def format_duration(seconds: float) -> str:
    """Format an elapsed or remaining duration in seconds as `M:SS` or `H:MM:SS`."""
    whole_seconds = int(round(seconds))
    hours = whole_seconds // 3600
    minutes = (whole_seconds % 3600) // 60
    secs = whole_seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def display_with_handle(obj: object) -> object | None:
    """Display `obj` and return its IPython display handle, or None when there is no IPython shell to update.

    Outside IPython (plain `python`, e.g. a Slurm job), `display(..., display_id=True)` prints the object's repr and
    returns None, so callers must not update the result in place.
    """
    from IPython import get_ipython
    from IPython.display import display

    if get_ipython() is None:
        return None
    return display(obj, display_id=True)


class NullProgress:
    """Headless no-op progress bar with the same interface as `HtmlProgress`."""

    def __init__(self, total: int = 0, initial: int = 0, description: str = "", unit: str = "it") -> None:
        self.total = total
        self.n = initial
        self.description = description
        self.unit = unit
        self.postfix = ""
        self.closed = False

    def update(self, n: int = 1) -> None:
        self.n += n

    def reset(self, total: int) -> None:
        self.total = total
        self.n = 0

    def set_description(self, description: str) -> None:
        self.description = description

    def set_postfix(self, **values: str) -> None:
        self.postfix = ", ".join(f"{k}={v}" for k, v in values.items())

    def close(self) -> None:
        self.closed = True


class HtmlProgress:
    """In-place HTML notebook progress bar redrawn through an IPython display handle.

    Without an IPython shell (plain Python under Slurm) there is no handle to redraw: the bar instead prints a plain-text
    status line to stdout at most every `HEADLESS_PROGRESS_INTERVAL_SEC`, and once on close.
    """

    def __init__(
        self,
        total: int,
        initial: int,
        description: str,
        unit: str,
        min_interval_sec: float = PROGRESS_INTERVAL_SEC,
    ) -> None:
        from IPython.display import HTML

        for name, value in (("total", total), ("initial", initial)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if initial > total:
            raise ValueError(f"initial ({initial}) is above total ({total})")
        if min_interval_sec < 0:
            raise ValueError(f"min_interval_sec must be >= 0, got {min_interval_sec!r}")
        self._html_cls = HTML
        self.total = total
        self.n = initial
        self.description = description
        self.unit = unit
        self.min_interval_sec = min_interval_sec
        self.postfix = ""
        self.closed = False
        self.start_n = initial
        self.start_time = time.perf_counter()
        self.handle = display_with_handle(self._html_cls(self.render_html()))
        self.last_draw_time = time.perf_counter()
        if self.handle is None:
            self.print_status()

    @property
    def headless(self) -> bool:
        return self.handle is None

    def render_status(self) -> str:
        elapsed = time.perf_counter() - self.start_time
        done_since_start = self.n - self.start_n
        fraction = min(max((self.n / self.total) if self.total > 0 else 0.0, 0.0), 1.0)
        if done_since_start > 0 and elapsed > 0:
            rate = done_since_start / elapsed
            remaining = format_duration((self.total - self.n) / rate)
            rate_text = f"{rate:.2f} {self.unit}/s" if rate >= 1 else f"{1 / rate:.2f} s/{self.unit}"
        else:
            remaining = "?"
            rate_text = f"? {self.unit}/s"
        status = f"{self.n}/{self.total} ({100 * fraction:.0f}%) [{format_duration(elapsed)}<{remaining}, {rate_text}]"
        if self.postfix:
            status = f"{status} {self.postfix}"
        return status

    def print_status(self) -> None:
        print(f"[progress] {self.description}: {self.render_status()}", file=sys.stdout, flush=True)

    def render_html(self) -> str:
        status = self.render_status()
        fraction = min(max((self.n / self.total) if self.total > 0 else 0.0, 0.0), 1.0)
        return (
            "<div style='font-family: monospace; font-size: 12px; display: flex; align-items: center; gap: 8px; margin: 2px 0'>"
            f"<span>{html.escape(self.description)}</span>"
            f"<div style='flex: 0 0 240px; height: 10px; border-radius: 3px; overflow: hidden; {PROGRESS_TRACK_STYLE}'>"
            f"<div style='width: {100 * fraction:.2f}%; height: 100%; {PROGRESS_FILL_STYLE}'></div></div>"
            f"<span>{html.escape(status)}</span>"
            "</div>"
        )

    def draw(self, force: bool) -> None:
        if self.closed:
            raise RuntimeError(f"progress bar {self.description!r} is closed")
        now = time.perf_counter()
        if self.headless:
            # Forced draws are throttled too: a per-step chunk bar reaching its total would otherwise print every step
            if now - self.last_draw_time >= HEADLESS_PROGRESS_INTERVAL_SEC:
                self.print_status()
                self.last_draw_time = now
            return
        if not force and now - self.last_draw_time < self.min_interval_sec:
            return
        self.handle.update(self._html_cls(self.render_html()))
        self.last_draw_time = now

    def update(self, n: int = 1) -> None:
        self.n += n
        if self.n > self.total:
            raise ValueError(f"progress bar {self.description!r} went past its total: {self.n} > {self.total}")
        self.draw(force=self.n == self.total)

    def reset(self, total: int) -> None:
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise ValueError(f"total must be a non-negative integer, got {total!r}")
        self.total = total
        self.n = 0
        self.start_n = 0
        self.start_time = time.perf_counter()
        self.draw(force=True)

    def set_description(self, description: str) -> None:
        self.description = description
        self.draw(force=False)

    def set_postfix(self, **values: str) -> None:
        self.postfix = ", ".join(f"{k}={v}" for k, v in values.items())
        self.draw(force=True)

    def close(self) -> None:
        if self.closed:
            return
        if self.headless:
            self.print_status()
        else:
            self.draw(force=True)
        self.closed = True
