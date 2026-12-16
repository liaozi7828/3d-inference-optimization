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
    raised = MemoryBudget(limit_mib=5800, max_batch=4)
    assert raised.capacity(64) == 4
    assert raised.capacity(96) == 2


def test_full_batch_dispatched_without_batch_wait():
    async def run():
        scheduler = Scheduler(MemoryBudget(max_batch=1), wait_s=5)
        loop = asyncio.get_running_loop()
        now = loop.time()
        job = Job("ready", None, 42, (6, 64), "online", now, now + 10, loop.create_future())
        scheduler.submit(job)
        assert await asyncio.wait_for(scheduler.take(), timeout=.5) == [job]
    asyncio.run(run())


def test_partial_batch_wakes_when_filled():
    async def run():
        scheduler = Scheduler(MemoryBudget(), wait_s=5)
        loop = asyncio.get_running_loop()
        now = loop.time()
        jobs = [Job(str(i), None, 42, (6, 64), "online", now, now + 10, loop.create_future())
                for i in range(2)]
        scheduler.submit(jobs[0])
        task = asyncio.create_task(scheduler.take())
        await asyncio.sleep(0)
        scheduler.submit(jobs[1])
        assert await asyncio.wait_for(task, timeout=.5) == jobs
    asyncio.run(run())


def test_short_deadline_does_not_wait_for_batch():
    async def run():
        scheduler = Scheduler(MemoryBudget(), wait_s=5)
        loop = asyncio.get_running_loop()
        now = loop.time()
        job = Job("urgent", None, 42, (6, 64), "online", now, now + 1, loop.create_future())
        scheduler.submit(job)
        assert await asyncio.wait_for(scheduler.take(), timeout=.5) == [job]
    asyncio.run(run())


def test_gpu_can_dispatch_while_previous_asset_is_exported():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    from inference.worker import Worker

    async def run():
        loop = asyncio.get_running_loop()
        scheduler = Scheduler(MemoryBudget(max_batch=1))
        worker = Worker.__new__(Worker)
        worker.overlap_export = True
        second_started = threading.Event()
        now = loop.time()
        jobs = [Job(str(i), None, 42, (6, 64), "online", now, now + 5, loop.create_future())
                for i in range(2)]

        def infer(batch):
            if batch == [jobs[1]]:
                second_started.set()
            return batch

        def persist(batch):
            if batch == [jobs[0]]:
                assert second_started.wait(2), "GPU dispatch blocked on the previous export"
            return {job.id: {"peak_mib": 1} for job in batch}

        worker.infer = infer
        worker.persist = persist
        for job in jobs:
            scheduler.submit(job)

        with ThreadPoolExecutor(max_workers=1) as executor:
            task = asyncio.create_task(worker.run(scheduler, executor))
            try:
                results = await asyncio.wait_for(asyncio.gather(*(job.future for job in jobs)), timeout=5)
                assert all(result["peak_mib"] == 1 for result in results)
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
    asyncio.run(run())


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
