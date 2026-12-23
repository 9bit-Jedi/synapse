"""Time search.py on 100 queries (every 7th of queries_v2.jsonl). Writes data/eval/latency_p4a.json with the load phase, every per-query time and the machine load before and after."""
import json
import re
import subprocess

DATA_DIR = "data/eval/"
QUERY_STEP = 7
QUERY_COUNT = 100

queries = [json.loads(line)["query"].replace("\n", " ") for line in open(DATA_DIR + "queries_v2.jsonl")][::QUERY_STEP][:QUERY_COUNT]
load_before = open("/proc/loadavg").read().split()[:3]
output = subprocess.run([".venv/bin/python", "scripts/v2/search.py"] + queries, capture_output=True, text=True).stdout
load_after = open("/proc/loadavg").read().split()[:3]

load_seconds = float(re.search(r"loaded in ([\d.]+) s", output).group(1))
search_milliseconds = [float(value) for value in re.findall(r"search time: (\d+) ms", output)]
sorted_times = sorted(search_milliseconds)
result = dict(
    query_count=len(search_milliseconds),
    load_phase_seconds=load_seconds,
    search_milliseconds=search_milliseconds,
    p50_milliseconds=sorted_times[len(sorted_times) // 2],
    p95_milliseconds=sorted_times[int(len(sorted_times) * 0.95)],
    max_milliseconds=sorted_times[-1],
    load_average_1_5_15_before=load_before,
    load_average_1_5_15_after=load_after,
)
json.dump(result, open(DATA_DIR + "latency_p4a.json", "w"), indent=1)
print({key: value for key, value in result.items() if key != "search_milliseconds"})
