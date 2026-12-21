"""Shared bounds for live reader counts, timeouts and delays."""

from threading import TIMEOUT_MAX

from vntts.numeric_values import optional_finite_number


def finite_seconds(value: object, name: str) -> float:
    seconds = optional_finite_number(int(value) if isinstance(value, bool) else value)
    if seconds is None:
        raise ValueError(f"{name} must be finite")
    return seconds


def positive_seconds(value: object, name: str) -> float:
    seconds = finite_seconds(value, name)
    if seconds <= 0:
        raise ValueError(f"{name} must be positive")
    return seconds


def nonnegative_seconds(value: object, name: str) -> float:
    seconds = finite_seconds(value, name)
    if seconds < 0:
        raise ValueError(f"{name} must not be negative")
    return seconds


def thread_seconds(seconds: float, name: str) -> float:
    if seconds > TIMEOUT_MAX:
        raise ValueError(f"{name} exceeds the thread timeout range")
    return seconds


def positive_wait_seconds(value: object, name: str) -> float:
    return thread_seconds(positive_seconds(value, name), name)


def wait_timeout_seconds(value: float) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("timeout_seconds must be finite") from error
    return thread_seconds(
        max(0.0, finite_seconds(timeout, "timeout_seconds")), "timeout_seconds"
    )


def positive_count(value: object, name: str) -> int:
    if isinstance(value, int):
        count = int(value)
    elif isinstance(value, float) and value.is_integer():
        count = int(value)
    else:
        raise ValueError(f"{name} must be an integer")
    if count < 1:
        raise ValueError(f"{name} must be positive")
    return count
