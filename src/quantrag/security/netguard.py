from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterable

_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", ""}
_original_connect = socket.socket.connect
_original_connect_ex = socket.socket.connect_ex
_original_getaddrinfo = socket.getaddrinfo

_enabled = False
_allowed_hosts: set[str] = set()
_allowed_addresses: set[str] = set()
blocked_attempts: list[str] = []


class OfflineViolation(RuntimeError):
    pass


def _host_of(address: object) -> str | None:
    host = address[0] if isinstance(address, tuple) else address
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    return None if host is None else str(host).split("%")[0]


def _is_allowed(host: str | None) -> bool:
    if host is None or host.lower() in _LOCAL_NAMES or host in _allowed_hosts or host in _allowed_addresses:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(sock: socket.socket, address: object) -> None:
    if sock.family == getattr(socket, "AF_UNIX", None):
        return
    if not _is_allowed(_host_of(address)):
        blocked_attempts.append(str(address))
        raise OfflineViolation(f"Blocked outbound connection to {address!r}")


def _guarded_connect(self, address):
    _check(self, address)
    return _original_connect(self, address)


def _guarded_connect_ex(self, address):
    _check(self, address)
    return _original_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    name = _host_of(host)
    if not _is_allowed(name):
        blocked_attempts.append(f"dns:{host}")
        raise OfflineViolation(f"Blocked DNS lookup for {host!r}")
    results = _original_getaddrinfo(host, *args, **kwargs)
    if name in _allowed_hosts:
        _allowed_addresses.update(str(info[4][0]) for info in results)
    return results


def enable(allowed_hosts: Iterable[str] = ()) -> None:
    global _enabled
    _allowed_hosts.update(allowed_hosts)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
    _enabled = True


def disable() -> None:
    global _enabled
    socket.socket.connect = _original_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _original_connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = _original_getaddrinfo  # type: ignore[assignment]
    _allowed_hosts.clear()
    _allowed_addresses.clear()
    _enabled = False


def is_enabled() -> bool:
    return _enabled
