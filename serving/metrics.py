from prometheus_client import Counter, Gauge, Histogram


JOBS = Counter("mesh_jobs_total", "Completed/rejected mesh jobs", ("outcome", "priority"))
QUEUE = Histogram("mesh_queue_seconds", "Time before dispatch", ("priority",))
LATENCY = Histogram("mesh_request_seconds", "HTTP request time", ("priority",),
                    buckets=(.1, .25, .5, 1, 2, 3, 5, 8, 15, 30, 60))
BATCH = Histogram("mesh_batch_size", "GPU dispatch batch size", buckets=(1, 2, 4))
PENDING = Gauge("mesh_queue_pending", "Jobs currently waiting for a worker")
VRAM = Gauge("mesh_peak_allocated_mib", "Peak PyTorch allocation for last GPU batch")
