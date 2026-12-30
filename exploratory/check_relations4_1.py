
import json
import re
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

GT_FILE = Path("retrieval_results13_gt.json")

BASELINE_FILE = Path("retrieval_results13_gt_baseline.jsonl")

NON_DEM_FILE = Path("retrieval_results13_nondemvariant_updated.jsonl")


# ============================================================
# LOAD GT INDICES
# ============================================================

with open(GT_FILE, "r", encoding="utf-8") as f:
    gt_data = json.load(f)

gt_indices = set(gt_data.keys())

print(f"GT indices loaded: {len(gt_indices)}")


# ============================================================
# LOAD JSONL INDICES
# ============================================================

def load_indices(path, strip_variants=False):

    indices = set()
    invalid_lines = []

    with open(path, "r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                idx = record.get("idx")

                if idx is None:
                    continue

                idx = str(idx).strip()

                # Strip only the final numeric variant suffix
                if strip_variants:
                    idx = re.sub(r"_\d+$", "", idx)

                indices.add(idx)

            except json.JSONDecodeError:
                invalid_lines.append(line_number)

    return indices, invalid_lines


# ============================================================
# VALIDATE INDICES
# ============================================================

def validate_file(label, path, strip_variants=False):

    indices, invalid_lines = load_indices(
        path,
        strip_variants=strip_variants
    )

    present = indices & gt_indices
    absent = indices - gt_indices

    total = len(indices)

    print("\n" + "=" * 55)
    print(label)
    print("=" * 55)

    print(f"Total unique indices: {total}")
    print(f"Present in GT: {len(present)}")
    print(f"Absent from GT: {len(absent)}")

    if total:
        print(f"Present percentage: {len(present) / total * 100:.2f}%")
        print(f"Absent percentage: {len(absent) / total * 100:.2f}%")

    print(f"Invalid JSONL lines: {len(invalid_lines)}")

    if absent:
        print("\nIndices absent from GT:")
        for idx in sorted(absent):
            print(idx)

    if invalid_lines:
        print("\nInvalid JSONL line numbers:")
        print(invalid_lines)

    return present, absent


# ============================================================
# MAIN
# ============================================================

baseline_present, baseline_absent = validate_file(
    "BASELINE",
    BASELINE_FILE,
    strip_variants=False
)

nondem_present, nondem_absent = validate_file(
    "NON-DEMOGRAPHIC VARIANT",
    NON_DEM_FILE,
    strip_variants=True
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("FINAL SUMMARY")
print("=" * 55)

print("\nBASELINE")
print(f"Present: {len(baseline_present)}")
print(f"Absent:  {len(baseline_absent)}")

print("\nNON-DEMOGRAPHIC VARIANT")
print(f"Present: {len(nondem_present)}")
print(f"Absent:  {len(nondem_absent)}")

print("\nVALIDATION COMPLETED")
