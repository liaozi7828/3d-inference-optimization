from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryBudget:
    limit_mib: int = 5600
    resident_mib: int = 4000
    per_image_mib: int = 450
    max_batch: int = 2

    def capacity(self, resolution):
        # Conservative local calibration for the service's resolution buckets.
        transient = self.per_image_mib + max(0, resolution - 64) * 12
        return max(0, min(self.max_batch, (self.limit_mib - self.resident_mib) // transient))
