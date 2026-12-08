import asyncio

import pytest

from inference.memory_manager import MemoryBudget
from inference.scheduler import Job, QueueDeadline, QueueFull, Scheduler


def test_compatible_batch_and_overload():
    async def run():
        scheduler = Scheduler(MemoryBudget(), limit=3, wait_s=0)
        loop = asyncio.get_running_loop()
        now = loop.time()

        def make(name, priority, key=(6, 64)):
            return Job(name, None, 42, key, priority, now, now + 5, loop.create_future())

        bulk = make("bulk", "bulk")
        online = make("online", "online")
        other = make("other", "bulk", (8, 96))
        for job in (bulk, online, other):
            scheduler.submit(job)
        with pytest.raises(QueueFull):
            scheduler.submit(make("extra", "online"))
        assert [job.id for job in await scheduler.take()] == ["online", "bulk"]
        assert [job.id for job in await scheduler.take()] == ["other"]
        scheduler.submit(bulk)
        scheduler.expire(bulk)
        with pytest.raises(QueueDeadline):
            await bulk.future
        assert not scheduler.pending
    asyncio.run(run())


def test_resolution_budget():
    budget = MemoryBudget(limit_mib=4900)
    assert budget.capacity(64) == 2
    assert budget.capacity(96) == 1


def test_oom_batch_splits_once(tmp_path):
    from types import SimpleNamespace

    import torch
    from inference.worker import Worker

    class Mesh:
        vertices = [0, 1, 2]
        faces = [0]
        extents = torch.ones(3)
        is_watertight = False

        def export(self, file_type):
            assert file_type == "glb"
            return b"glTF"

    worker = Worker.__new__(Worker)
    worker.output = tmp_path
    jobs = [SimpleNamespace(id="a"), SimpleNamespace(id="b")]
    calls = []

    def generate(batch):
        calls.append([job.id for job in batch])
        if len(batch) > 1 or batch[0].id == "b":
            raise torch.OutOfMemoryError("injected allocation failure")
        return [Mesh()], {"wall_ms": 1, "memory": {"peak_allocated_mib": 1}}

    worker.generate = generate
    results = worker.execute(jobs)
    assert calls == [["a", "b"], ["a"], ["b"]]
    assert results["a"]["retried"] and results["b"] is None
    assert (tmp_path / "a.glb").is_file()
