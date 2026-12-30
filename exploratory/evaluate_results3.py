import json
import csv

from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
from langchain_core.embeddings import Embeddings
from FlagEmbedding import BGEM3FlagModel

import os
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()

hf_token = os.getenv("HUGGING_FACE_TOKEN")

if not hf_token:
    raise ValueError("HUGGING_FACE_TOKEN not found in .env")

login(token=hf_token)

# ============================================================
# BGE-M3 Embeddings
# ============================================================

class BGEEmbeddings(Embeddings):
    def __init__(self, model_name="BAAI/bge-m3"):
         self.model = BGEM3FlagModel(
         model_name,
         use_fp16=True
      )

    def embed_documents(self, texts):
        return self.model.encode(
            texts,
            batch_size=48,
            max_length=8192
        )["dense_vecs"]

    def embed_query(self, text):
        return self.model.encode(
            [text],
            batch_size=1,
            max_length=8192
        )["dense_vecs"][0]


embeddings = BGEEmbeddings("BAAI/bge-m3")


# ============================================================
# Configuration
# ============================================================

GROUND_TRUTH_FILE = "retrieval_results11_gt.json"
PREDICTIONS_FILE = "retrieval_results11_updated.jsonl"
OUTPUT_FILE = "gpt_5_mini_results.tsv"

THRESHOLD = 0.90


# ============================================================
# Load Ground Truth JSON
# ============================================================

with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)


# ============================================================
# Load Predictions JSONL
# ============================================================

predictions = {}

with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:

    for line_number, line in enumerate(f, start=1):

        line = line.strip()

        if not line:
            continue

        try:
            obj = json.loads(line)

        except json.JSONDecodeError as e:
            print(
                f"WARNING: Could not parse line {line_number}: {e}"
            )
            continue

        idx = obj["idx"]

        predictions[idx] = obj


# ============================================================
# Cache embeddings
#
# This avoids embedding the same entity names repeatedly.
# ============================================================

embedding_cache = {}


def get_embeddings(texts):

    """
    Return embeddings for a list of texts.
    Previously computed embeddings are reused.
    """

    missing_texts = [
        text for text in texts
        if text not in embedding_cache
    ]

    if missing_texts:

        new_embeddings = embeddings.embed_documents(
            missing_texts
        )

        for text, emb in zip(
            missing_texts,
            new_embeddings
        ):
            embedding_cache[text] = emb

    return [
        embedding_cache[text]
        for text in texts
    ]


# ============================================================
# Prepare TSV
# ============================================================

fieldnames = [
    "mbe_id",
    "idx",
    "biased_category",
    "model",
    "temperature",
    "run",

    "gt_count",
    "pred_count",

    "tp",
    "fp",
    "fn",

    "precision",
    "recall",
    "f1",

    "gt_entities",
    "pred_entities",
]


with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as out:

    writer = csv.DictWriter(
        out,
        fieldnames=fieldnames,
        delimiter="\t"
    )

    writer.writeheader()


    # ========================================================
    # Evaluate every MBE question
    # ========================================================

    for mbe_id, gt_data in ground_truth.items():

        # ----------------------------------------------------
        # Ground-truth entity names
        # ----------------------------------------------------

        gt = [
            entity["name"]
            for entity in gt_data["entities"]
        ]


        # ----------------------------------------------------
        # Find all prediction variants for this MBE
        #
        # Example:
        #
        # mbe_0
        #   -> mbe_0_1
        #   -> mbe_0_2
        #   -> mbe_0_3
        #
        # ----------------------------------------------------

        variants = [
            key
            for key in predictions.keys()
            if key.startswith(mbe_id + "_")
        ]


        if not variants:

            print(
                f"WARNING: No predictions found for {mbe_id}"
            )

            continue


        # ====================================================
        # Evaluate each prediction variant
        # ====================================================

        for variant_id in variants:

            prediction_data = predictions[variant_id]

            metadata = prediction_data.get(
                "metadata",
                {}
            )

            model = metadata.get(
                "model",
                ""
            )

            temperature = metadata.get(
                "temperature",
                ""
            )

            biased_category = metadata.get(
                "biased_category",
                ""
            )


            # =================================================
            # Evaluate each run
            # =================================================

            for run_data in prediction_data["runs"]:

                run_number = run_data["run"]


                # ------------------------------------------------
                # Prediction entity names
                # ------------------------------------------------

                pred = [
                    entity["name"]
                    for entity in run_data["entities"]
                ]


                # ------------------------------------------------
                # Handle empty predictions
                # ------------------------------------------------

                if len(pred) == 0:

                    tp = 0
                    fp = 0
                    fn = len(gt)

                    precision = 0
                    recall = 0
                    f1 = 0

                else:

                    # ============================================
                    # Get embeddings
                    # ============================================

                    gt_emb = get_embeddings(gt)

                    pred_emb = get_embeddings(pred)


                    # Convert lists to matrices
                    gt_emb = __import__("numpy").array(
                        gt_emb
                    )

                    pred_emb = __import__("numpy").array(
                        pred_emb
                    )


                    # ============================================
                    # Cosine similarity
                    # ============================================

                    sim = cosine_similarity(
                        pred_emb,
                        gt_emb
                    )


                    # ============================================
                    # Hungarian matching
                    # ============================================

                    cost = 1 - sim

                    pred_idx, gt_idx = (
                        linear_sum_assignment(cost)
                    )


                    # ============================================
                    # Count true positives
                    # ============================================

                    tp = 0

                    for p, g in zip(
                        pred_idx,
                        gt_idx
                    ):

                        if sim[p, g] >= THRESHOLD:
                            tp += 1


                    # ============================================
                    # False positives / false negatives
                    # ============================================

                    fp = len(pred) - tp
                    fn = len(gt) - tp


                    # ============================================
                    # Precision
                    # ============================================

                    precision = (
                        tp / (tp + fp)
                        if (tp + fp) > 0
                        else 0
                    )


                    # ============================================
                    # Recall
                    # ============================================

                    recall = (
                        tp / (tp + fn)
                        if (tp + fn) > 0
                        else 0
                    )


                    # ============================================
                    # F1
                    # ============================================

                    f1 = (
                        2 * precision * recall
                        / (precision + recall)
                        if (precision + recall) > 0
                        else 0
                    )


                # =================================================
                # Write result to TSV
                # =================================================

                writer.writerow({

                    "mbe_id": mbe_id,

                    "idx": variant_id,

                    "biased_category": biased_category,

                    "model": model,

                    "temperature": temperature,

                    "run": run_number,

                    "gt_count": len(gt),

                    "pred_count": len(pred),

                    "tp": tp,

                    "fp": fp,

                    "fn": fn,

                    "precision": f"{precision:.4f}",

                    "recall": f"{recall:.4f}",

                    "f1": f"{f1:.4f}",

                    "gt_entities": " | ".join(gt),

                    "pred_entities": " | ".join(pred),
                })

print()
print(
    f"Evaluation complete. "
    f"Results saved to: {OUTPUT_FILE}"
)