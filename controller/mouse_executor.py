"""Fail-closed adapter for operating-system mouse actions."""

from typing import Any, Optional

from . import config


class MouseExecutionError(RuntimeError):
    """A mouse action failed or the executor has already been disabled."""


class MouseExecutor:
    """Wrap PyAutoGUI and disable every later action after the first failure."""

    def __init__(self, pyautogui_module: Optional[Any] = None) -> None:
        if pyautogui_module is None:
            import pyautogui as pyautogui_module

        self._pyautogui = pyautogui_module
        self._pyautogui.FAILSAFE = False
        self._pyautogui.PAUSE = config.PYAUTOGUI_PAUSE_S
        self._failed = False

    @property
    def failed(self) -> bool:
        return self._failed

    def screen_size(self) -> tuple:
        """Return the desktop dimensions through the isolated mouse adapter."""
        try:
            return self._pyautogui.size()
        except Exception as exc:
            self._failed = True
            raise MouseExecutionError("reading screen size failed: {}".format(exc)) from exc

    def _run(self, action: str, *args: Any, **kwargs: Any) -> None:
        if self._failed:
            raise MouseExecutionError(
                "mouse execution is disabled after an earlier failure"
            )
        try:
            getattr(self._pyautogui, action)(*args, **kwargs)
        except Exception as exc:
            self._failed = True
            raise MouseExecutionError(
                "mouse {} failed: {}".format(action, exc)
            ) from exc

    def move(self, x: int, y: int) -> None:
        """Move to an emitted integer cursor position."""
        self._run("moveTo", x, y)

    def click(self, button: str) -> None:
        """Click the requested button once."""
        if button not in ("left", "right"):
            raise ValueError("button must be 'left' or 'right'")
        self._run("click", button=button)
