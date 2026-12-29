import asyncio

from korshmer.collaboration.client import CollaborationClient


class _Socket:
    def __init__(self):
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.Event().wait()

    async def close(self):
        self.closed = True


def test_disconnect_leaves_no_receive_loop_running(monkeypatch):
    socket = _Socket()

    async def opened(self):
        return socket

    monkeypatch.setattr(CollaborationClient, "_open", opened)

    async def run():
        peer = CollaborationClient("ws://localhost:1", "session")
        await peer.connect()
        await asyncio.sleep(0)
        await peer.disconnect()
        await asyncio.sleep(0)
        loops = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        return loops, peer

    loops, peer = asyncio.run(run())
    assert socket.closed
    assert loops == []
    assert peer.websocket is None


def test_connecting_again_leaves_one_receive_loop(monkeypatch):
    sockets = []

    async def opened(self):
        sockets.append(_Socket())
        return sockets[-1]

    monkeypatch.setattr(CollaborationClient, "_open", opened)

    async def run():
        peer = CollaborationClient("ws://localhost:1", "session")
        await peer.connect()
        await asyncio.sleep(0)
        await peer.connect()
        await asyncio.sleep(0)
        loops = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        count = len(loops)
        await peer.disconnect()
        return count

    assert asyncio.run(run()) == 1
    assert sockets[0].closed
