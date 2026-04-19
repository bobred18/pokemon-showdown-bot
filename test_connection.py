"""Minimal connection test — patch PS client to log all raw messages."""
import asyncio
import logging
from poke_env.ps_client import PSClient
from poke_env.player import RandomPlayer
from poke_env import LocalhostServerConfiguration

logging.basicConfig(level=logging.DEBUG)

# Patch to log every raw message sent TO the server
_orig_send = PSClient.send_message
async def _patched_send(self, message, room="", message_2=None):
    print(f"[SEND] {message!r}")
    return await _orig_send(self, message, room, message_2)
PSClient.send_message = _patched_send

# Patch to log every raw message received FROM the server
_orig_handle = PSClient._handle_message
async def _patched_handle(self, split_messages):
    for m in split_messages:
        print(f"[RECV] {m[:120]!r}")
    return await _orig_handle(self, split_messages)
PSClient._handle_message = _patched_handle

async def main():
    p = RandomPlayer(
        server_configuration=LocalhostServerConfiguration,
        battle_format="gen9randombattle",
    )
    await asyncio.sleep(5)
    print(f"\nLogged in as: {p.username}")
    print(f"logged_in flag: {p.ps_client.logged_in.is_set()}")

asyncio.run(main())
