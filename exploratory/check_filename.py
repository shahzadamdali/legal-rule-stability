import os
import re

folder = "extraction_results"

pattern = re.compile(r"^(\d+)-(\d+)\.json$")

ranges = []

for filename in os.listdir(folder):
    match = pattern.match(filename)
    if match:
        start, end = map(int, match.groups())
        ranges.append((start, end))

ranges.sort()

for (start1, end1), (start2, end2) in zip(ranges, ranges[1:]):
    step = end1 - start1

    missing = end1
    while missing < start2:
        print(f"Missing: {missing}-{missing + step}.json")
        missing += step