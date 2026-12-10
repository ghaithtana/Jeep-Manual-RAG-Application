"""Measure retrieval against eight manually checked questions from DelucionQA."""
import argparse
import json
from pathlib import Path
from rag import PassageIndex

# ==============================================================================
# EVALUATION  ->  how good is the SEARCH? (not the written answers)
# ------------------------------------------------------------------------------
# TEST: 8 questions from eval/cases.json, each with the passage IDs that were
#       checked by hand.
# Hit@3: how many questions had a correct passage in the top 3 results.
# MRR@3: the average of 1 / (rank of the first correct passage). 1.0 would mean
#       always first.
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    # STEP 1 - Build the same index the app uses (TF-IDF, or MiniLM with --dense).
    index = PassageIndex(mode="dense" if args.dense else "lexical")
    # STEP 2 - Load the 8 test questions with their correct passage IDs.
    cases = json.loads(Path(__file__).with_name("eval").joinpath("cases.json").read_text())
    # hits counts the questions that were found; rr adds up 1/rank for the MRR.
    hits = 0
    rr = 0.0
    valid = {p["id"] for p in index.passages}
    print(f"{len(valid)} manual passages | {index.mode}")
    # STEP 3 - Run every question through search() and look for a correct passage.
    for case in cases:
        # Safety check: the expected passage IDs must exist in this index.
        assert set(case["accepted"]) <= valid
        # The IDs of the (up to 3) passages that search() returned.
        results = [p["id"] for p in index.search(case["question"])]
        # KEY LINE - rank = position (1, 2 or 3) of the first correct passage, or None if it is
        # missing.
        rank = next((i for i, p in enumerate(results, start=1) if p in case["accepted"]), None)
        # Found: count it and add 1/rank (1 for first place, 0.5 for second, 0.33 for third).
        if rank:
            hits += 1
            rr += 1 / rank
        print(f"{case['question']}\n  expected {case['accepted']} | returned {results}")
    # STEP 4 - Print the two results.
    print(f"Hit@3 {hits}/{len(cases)} | MRR@3 {rr / len(cases):.3f}")
