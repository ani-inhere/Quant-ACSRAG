from __future__ import annotations

import socket

import pytest

from quantrag.security import netguard


def test_blocks_external_traffic_and_dns():
    netguard.enable()
    with pytest.raises(netguard.OfflineViolation):
        socket.create_connection(("93.184.216.34", 443), timeout=1)
    with pytest.raises(netguard.OfflineViolation):
        socket.getaddrinfo("example.com", 443)
    assert len(netguard.blocked_attempts) == 2


def test_allows_loopback():
    netguard.enable()
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        socket.create_connection(server.getsockname(), timeout=1).close()
    finally:
        server.close()


def test_allows_configured_service_hosts():
    netguard.enable(allowed_hosts={"localhost", "qdrant"})
    assert socket.getaddrinfo("localhost", 80)
    with pytest.raises(netguard.OfflineViolation):
        socket.getaddrinfo("ollama.com", 443)


def test_system_enables_guard_for_its_own_services(system):
    assert netguard.is_enabled()
    assert system.health()["offline_guard"] is True
