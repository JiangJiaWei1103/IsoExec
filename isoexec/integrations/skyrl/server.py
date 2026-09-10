"""Serving compatibility for the certified vLLM wheel."""

import socket


def create_server_socket(address):
    """Bind one server per port; pinned vLLM's helper always enables reuse-port."""
    from vllm.utils.network_utils import is_valid_ipv6_address

    family = socket.AF_INET6 if is_valid_ipv6_address(address[0]) else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(address)
    except BaseException:
        sock.close()
        raise
    return sock
