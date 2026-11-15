"""Process-wide network kill switch.

MediLens never needs the internet at inference time. ``enforce_offline()``
patches Python's socket layer so that any attempt to reach a non-loopback
address (or even resolve a public hostname, which would leak a DNS query)
raises ``NetworkBlockedError``. The local web UI on 127.0.0.1 still works.

This is defence in depth: it stops accidental leaks from Python code in this
process. For a hard guarantee, also block the app with your OS firewall.
"""

from __future__ import annotations

import ipaddress
import socket

_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", ""}
_state = {"enforced": False}


class NetworkBlockedError(ConnectionError):
    pass


def _is_local_host(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode(errors="ignore")
    if host is None:
        return True
    host = str(host).strip("[]").split("%")[0].lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False  # a public hostname: refuse rather than resolve it
    return ip.is_loopback or ip.is_unspecified


def _check(address) -> None:
    # AF_UNIX addresses are str/bytes paths: always local.
    if isinstance(address, (str, bytes)):
        return
    if isinstance(address, tuple) and address:
        if not _is_local_host(address[0]):
            raise NetworkBlockedError(
                f"MediLens is offline-only: blocked connection to {address[0]!r}"
            )


def enforce_offline() -> None:
    """Block all non-loopback network access for the rest of this process."""
    if _state["enforced"]:
        return
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto
    orig_getaddrinfo = socket.getaddrinfo

    def connect(self, address):
        _check(address)
        return orig_connect(self, address)

    def connect_ex(self, address):
        _check(address)
        return orig_connect_ex(self, address)

    def sendto(self, data, *args):
        _check(args[-1])
        return orig_sendto(self, data, *args)

    def getaddrinfo(host, *args, **kwargs):
        if not _is_local_host(host):
            raise NetworkBlockedError(f"MediLens is offline-only: blocked DNS lookup of {host!r}")
        return orig_getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.socket.sendto = sendto
    socket.getaddrinfo = getaddrinfo
    _state["enforced"] = True


def is_offline_enforced() -> bool:
    return _state["enforced"]
