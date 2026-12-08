import asyncio
from dataclasses import dataclass


@dataclass
class Job:
    id: str
    image: object
    seed: int
    key: tuple
    priority: str
    arrived: float
    expires: float
    future: asyncio.Future


class QueueFull(Exception):
    pass


class QueueDeadline(Exception):
    pass


class Scheduler:
    def __init__(self, budget, limit=8, wait_s=0.015):
        self.pending = []
        self.event = asyncio.Event()
        self.budget, self.limit, self.wait_s = budget, limit, wait_s

    def submit(self, job):
        if len(self.pending) >= self.limit:
            raise QueueFull()
        if not self.budget.capacity(job.key[1]):
            raise ValueError("Request exceeds configured GPU memory budget")
        self.pending.append(job)
        self.event.set()

    def expire(self, job):
        if job in self.pending:
            self.pending.remove(job)
            if not job.future.done():
                job.future.set_exception(QueueDeadline())

    async def take(self):
        loop = asyncio.get_running_loop()
        while True:
            while not self.pending:
                self.event.clear()
                await self.event.wait()
            await asyncio.sleep(self.wait_s)
            now = loop.time()
            for job in self.pending[:]:
                if job.future.cancelled():
                    self.pending.remove(job)
                elif now >= job.expires:
                    self.expire(job)
            if not self.pending:
                continue
            # A bulk job aged >=2s gets the same dispatch rank as online.
            rank = lambda j: (j.priority != "online" and now - j.arrived < 2, j.arrived)
            ordered = sorted(self.pending, key=rank)
            first = ordered[0]
            batch = [job for job in ordered if job.key == first.key][:self.budget.capacity(first.key[1])]
            for job in batch:
                self.pending.remove(job)
            return batch
