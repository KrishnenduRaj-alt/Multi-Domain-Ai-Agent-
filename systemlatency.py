# latency_benchmark.py

import time
import numpy as np

# Dummy model function (replace with your real inference engine)
def model_fn(query):
    time.sleep(0.05)  # simulate 50ms response time
    return "ok"

queries = ["Q"] * 100
latencies = []

# Measure latencies
for q in queries:
    start = time.perf_counter()
    _ = model_fn(q)
    end = time.perf_counter()
    latencies.append((end - start) * 1000)  # convert to milliseconds

latencies = np.array(latencies)

# Compute metrics
p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)
throughput = len(queries) / latencies.sum()  # queries per second

# Print results in table format
print("\n=== System Latency Benchmark ===")
print(f"{'Metric':25} | {'Value (ms / qps)'}")
print("-" * 40)
print(f"{'p50 latency (ms)':25} | {p50:.2f}")
print(f"{'p95 latency (ms)':25} | {p95:.2f}")
print(f"{'p99 latency (ms)':25} | {p99:.2f}")
print(f"{'Throughput (queries/sec)':25} | {throughput:.2f}")
