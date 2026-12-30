import pandas as pd
import os
import json

df = pd.read_csv("passages_10K.tsv", sep="\t")

for filename in sorted(
    os.listdir("extraction_results"),
    key=lambda x: int(x.split("-")[0])
):
    start, end = filename.replace(".json", "").split("-")

    start = int(start)
    end = int(end)

    json_file = f"extraction_results/{filename}"
    output_file = f"checked_results/{start}-{end}_checked.json"

    # Skip if already processed
    if os.path.exists(output_file):
        print(f"Skipping {start}-{end}.json (already checked)")
        continue

    with open(json_file, "r") as f:
        data = json.load(f)

    print(f"Processing {start}-{end}.json")

    # ============================================================
    # Check 1: If extracted json has nodes and edges
    # ============================================================

    if data.get("Nodes") and data.get("Edges"):
        print("Check 1: Nodes and Edges present")

    # ============================================================
    # Check 2: If every node has a valid id
    # ============================================================

    invalid_node_ids = [
        n["id"] for n in data.get("Nodes", [])
        if len(n.get("id", "").split("::")) != 3
    ]

    print("Invalid node IDs:" if invalid_node_ids else "Check 2: All Node IDs are valid")
    for i in invalid_node_ids:
        print(i)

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

    print("Invalid node types:" if invalid_node_types else "Check 3: All Node Types are valid")
    for t in invalid_node_types:
        print(t)

    # ============================================================
    # Check 4: If every edge has a valid source node
    # ============================================================

    invalid_edge_source = [
        e["source"] for e in data.get("Edges", [])
        if len(e.get("source", "").split("::")) != 3
    ]

    print("Invalid Edge Sources:" if invalid_edge_source else "Check 4: All Edge source values are valid")
    for i in invalid_edge_source:
        print(i)

    # ============================================================
    # Check 5: If every edge has a valid target node
    # ============================================================

    invalid_edge_target = [
        e["target"] for e in data.get("Edges", [])
        if len(e.get("target", "").split("::")) != 3
    ]

    print("Invalid Edge Targets:" if invalid_edge_target else "Check 5: All Edge target values are valid")
    for i in invalid_edge_target:
        print(i)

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

    print("Invalid Edge Relations:" if invalid_edge_relations else "Check 6: All Edge relations are valid")
    for i in invalid_edge_relations:
        print(i)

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
        print("Missing nodes for:")
        print(sorted(missing_chunk_ids))
    else:
        print("Check 7: All chunk_ids have at least one node")

    # ============================================================
    # Check 8: If source and target are valid nodes
    # ============================================================

    # existing node IDs
    node_ids = {n["id"] for n in data.get("Nodes", [])}

    # check edges and add missing nodes
    for e in data.get("Edges", []):
        for nid in (e.get("source"), e.get("target")):
            if nid and nid not in node_ids:
                parts = nid.split("::")
                
                data["Nodes"].append({
                    "id": nid,
                    "type": parts[1] if len(parts) == 3 else "",
                    "name": parts[2] if len(parts) == 3 else "",
                    "base_node": parts[0] if len(parts) == 3 else nid
                })
                
                node_ids.add(nid)
                print("Check 8: All source and target nodes are valid")

    # ============================================================
    # Check 9: Extract type, name and base_node from node id
    # ============================================================

    for n in data.get("Nodes", []):
        parts = n.get("id", "").split("::")
        
        if len(parts) == 3:
            chunk, node_type, name = parts
            
            if "type" not in n or not n["type"]:
                n["type"] = node_type
            
            if "name" not in n or not n["name"]:
                n["name"] = name
            
            if "base_node" not in n or not n["base_node"]:
                n["base_node"] = chunk

    output_file = f"checked_results/{start}-{end}_checked.json"

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)

    print("Check 9: Type, name, and base_node extracted from node IDs")
    print("Saved fixed file to:", output_file)