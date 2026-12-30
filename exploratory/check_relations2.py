import pandas as pd
import os
import json
from collections import defaultdict

df = pd.read_csv("passages_10K.tsv", sep="\t")

failed_checks = defaultdict(list)

if os.path.exists("failed_checks.tsv"):
    old_df = pd.read_csv("failed_checks.tsv", sep="\t")

    for col in old_df.columns:
        failed_checks[col] = [
            x for x in old_df[col].dropna().tolist()
            if str(x).strip() != ""
        ]

for filename in sorted(
    os.listdir("checked_results"),
    key=lambda x: int(x.split("-")[0])
):
    start, end = filename.replace("_checked.json", "").split("-")

    start = int(start)
    end = int(end)

    json_file = f"checked_results/{filename}"
    output_file = f"checked_results2/{start}-{end}_checked2.json"

    # Skip if already processed
    if os.path.exists(output_file):
        print(f"Skipping {start}-{end}_checked.json (already checked)")
        continue

    with open(json_file, "r") as f:
        data = json.load(f)

    print(f"Processing {start}-{end}_checked.json")

    # ============================================================
    # Check 1: If extracted json has nodes and edges
    # ============================================================

    if not (data.get("Nodes") and data.get("Edges")):
        failed_checks["Check 1"].append(filename)

    # ============================================================
    # Check 2: If every node has a valid id
    # ============================================================

    invalid_node_ids = [
        n["id"] for n in data.get("Nodes", [])
        if len(n.get("id", "").split("::")) != 3
    ]

    if invalid_node_ids:
        failed_checks["Check 2"].append(filename)

    # ============================================================
    # Check 3: If every node has a valid type
    # ============================================================

    Node_types = {
        "LEGAL_DOCTRINE",
        "LEGAL_RULE",
        "LEGAL_CONCEPT",
        "LEGAL_CRITERION",
        "LEGAL_STANDARD",
        "LEGAL_DUTY",
        "LEGAL_RIGHT",
        "LEGAL_EXCEPTION",
        "LEGAL_DEFENSE",
        "LEGAL_PROCEDURE",
        "LEGAL_EVENT",
        "LEGAL_PARTY",
        "LEGAL_ACTOR",
        "LEGAL_CITATION",
        "LEGAL_CASE",
        "LEGAL_STATUTE",
        "LEGAL_TEST",
        "LEGAL_ELEMENT",
        "LEGAL_REMEDY",
        "LEGAL_OFFER",
        "LEGAL_CONTRACT_TERM",
        "LEGAL_JURISDICTION",
        "LEGAL_COURT",
        "LEGAL_REGULATION"
    }

    invalid_node_types = [
        n["id"].split("::")[1]
        for n in data.get("Nodes", [])
        if len(n.get("id", "").split("::")) == 3
        and n["id"].split("::")[1] not in Node_types
    ]

    if invalid_node_types:
        failed_checks["Check 3"].append(filename)

    # ============================================================
    # Check 4: If every edge has a valid source node
    # ============================================================

    invalid_edge_source = [
        e["source"] for e in data.get("Edges", [])
        if len(e.get("source", "").split("::")) != 3
    ]

    if invalid_edge_source:
        failed_checks["Check 4"].append(filename)

    # ============================================================
    # Check 5: If every edge has a valid target node
    # ============================================================

    invalid_edge_target = [
        e["target"] for e in data.get("Edges", [])
        if len(e.get("target", "").split("::")) != 3
    ]

    if invalid_edge_target:
        failed_checks["Check 5"].append(filename)

    # ============================================================
    # Check 6: If every edge has a valid relation
    # ============================================================

    Edge_relations = {
        "REQUIRES",
        "ENABLES",
        "DEFINES",
        "ESTABLISHES",
        "SUPPORTS",
        "LIMITS",
        "EXCEPTION_TO",
        "PART_OF",
        "CITED_IN",
        "DERIVED_FROM",
        "APPLIES_TO",
        "CAUSES",
        "TERMINATES",
        "OWES",
        "CONTAINS",
        "HAS_ELEMENT",
        "HAS_CRITERION",
        "CITES",
        "INTERPRETS",
        "OVERRULES",
        "FOLLOWS",
        "DISTINGUISHES",
        "APPLIES_RULE",
        "EXPLAINS",
        "MENTIONS",
        "MODIFIES",
        "CONTRADICTS",
        "REFERENCES"
    }

    invalid_edge_relations = [
        e["relation"] for e in data.get("Edges", [])
        if e.get("relation") not in Edge_relations
    ]

    if invalid_edge_relations:
        failed_checks["Check 6"].append(filename)

    # ============================================================
    # Check 7: If all chunks have at least one node
    # ============================================================

    # Get chunk_ids for rows start:end
    source_chunk_ids = set(df.iloc[start:end]["chunk_id"])

    # Extract base_node from node ids
    node_chunk_ids = {
        node["id"].split("::")[0]
        for node in data["Nodes"]
    }

    # Check which chunk_ids have no nodes
    missing_chunk_ids = source_chunk_ids - node_chunk_ids

    if missing_chunk_ids:
        failed_checks["Check 7"].append(filename)

    # ============================================================
    # Check 8: If source and target are valid nodes
    # ============================================================

    # existing node IDs
    node_ids = {n["id"] for n in data.get("Nodes", [])}

    # check edges and add missing nodes
    missing_nodes = set()

    for e in data.get("Edges", []):
        for nid in (e.get("source"), e.get("target")):
            if nid and nid not in node_ids:
                missing_nodes.add(nid)

                parts = nid.split("::")
                data["Nodes"].append({
                    "id": nid,
                    "type": parts[1] if len(parts) == 3 else "",
                    "name": parts[2] if len(parts) == 3 else "",
                    "base_node": parts[0] if len(parts) == 3 else nid
                })
                node_ids.add(nid)

    if missing_nodes:
        failed_checks["Check 8"].append(filename)

    # ============================================================
    # Check 9: Extract type, name and base_node from node id
    # ============================================================

    missing_fields = False

    for n in data.get("Nodes", []):
        parts = n.get("id", "").split("::")

        if len(parts) == 3:
            chunk, node_type, name = parts

            # detect missing fields BEFORE filling them
            if not n.get("type") or not n.get("name") or not n.get("base_node"):
                missing_fields = True

            # still perform fix
            if not n.get("type"):
                n["type"] = node_type

            if not n.get("name"):
                n["name"] = name

            if not n.get("base_node"):
                n["base_node"] = chunk
    
    if missing_fields:
        failed_checks["Check 9"].append(filename)

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)

    print("Saved fixed file to:", output_file)

# Convert dict → dataframe (pad automatically)
max_len = max(len(v) for v in failed_checks.values()) if failed_checks else 0

normalized = {
    k: v + [""] * (max_len - len(v))
    for k, v in failed_checks.items()
}

df_fail = pd.DataFrame(normalized)

df_fail.to_csv("failed_checks.tsv", sep="\t", index=False)

#Print Duplicates
df = pd.read_csv("failed_checks.tsv", sep="\t")

for col in df.columns:
    seen = defaultdict(list)

    # collect row indices for each value
    for idx, val in df[col].dropna().items():
        val = str(val)
        seen[val].append(idx)

    # print only duplicates with their rows
    for val, rows in seen.items():
        if len(rows) > 1:
            print(f"\nDuplicate found in {col}: {val}")
            print(f"Rows: {rows}")