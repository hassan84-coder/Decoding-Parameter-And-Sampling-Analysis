"""
eval.py
Reads the three (already merged, both-models-combined) CSVs from results/
and produces:
    - Determinism:   1 table + 1 grouped bar plot
    - Hallucination: 1 table (per-difficulty) + 3 subplots (easy/medium/difficult)
    - Structure:     1 table (per-prompt) + 1 grouped bar plot (overall avg)

Run this AFTER merging your CSV with your teammate's CSV for each category.
"""

import os
import re
import json
import difflib
from itertools import combinations

import pandas as pd
import matplotlib.pyplot as plt

import config

RESULTS_DIR = config.RESULTS_DIR
CONFIG_ORDER = [c["name"] for c in config.CONFIGS]  # keep sweep order in plots


def load_csv(filename):
    path = os.path.join(RESULTS_DIR, filename)
    df = pd.read_csv(path)
    # keep config order consistent for plotting
    df["config_name"] = pd.Categorical(
        df["config_name"], categories=CONFIG_ORDER, ordered=True
    )
    return df


# ---------------------------------------------------------------------------
# 1. DETERMINISM
# ---------------------------------------------------------------------------

def pairwise_similarity(outputs):
    """Average pairwise difflib similarity ratio among a list of strings."""
    outputs = [str(o) for o in outputs]
    if len(outputs) < 2:
        return 1.0
    scores = []
    for a, b in combinations(outputs, 2):
        scores.append(difflib.SequenceMatcher(None, a, b).ratio())
    return sum(scores) / len(scores)


def eval_determinism():
    df = load_csv("results_determinism.csv")

    rows = []
    for (model, cfg_name, prompt_id), group in df.groupby(
        ["model", "config_name", "prompt_id"], observed=True
    ):
        score = pairwise_similarity(group["raw_output"].tolist())
        rows.append({"model": model, "config_name": cfg_name, "similarity": score})

    scored = pd.DataFrame(rows)

    table = scored.pivot_table(
        index="config_name", columns="model", values="similarity", observed=True
    ).reindex(CONFIG_ORDER)

    print("\n=== Determinism Table (avg pairwise similarity, 0-1) ===")
    print(table.round(3))
    table.to_csv(os.path.join(RESULTS_DIR, "eval_determinism_table.csv"))

    ax = table.plot(kind="bar", figsize=(9, 5))
    ax.set_title("Determinism: Output Similarity Across Repeated Runs")
    ax.set_ylabel("Avg. pairwise similarity (0-1)")
    ax.set_xlabel("Config")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot_determinism.png"))
    plt.close()

    return table


# ---------------------------------------------------------------------------
# 2. HALLUCINATION
# ---------------------------------------------------------------------------

def extract_difficulty(prompt_id):
    # expects ids like "hall_1_easy", "hall_2_medium", "hall_3_difficult"
    match = re.search(r"(easy|medium|difficult)$", prompt_id)
    return match.group(1) if match else prompt_id


def is_correct(output, expected_keywords_str):
    output_lower = str(output).lower()
    keywords = [k.strip().lower() for k in str(expected_keywords_str).split("|")]
    return any(k in output_lower for k in keywords)


def eval_hallucination():
    df = load_csv("results_hallucination.csv")

    # map prompt_id -> expected keywords (pulled from prompts.py, matched by id)
    from prompts import HALLUCINATION_PROMPTS
    keyword_map = {
        p["id"]: "|".join(p["expected_keywords"]) for p in HALLUCINATION_PROMPTS
    }
    df["expected_keywords"] = df["prompt_id"].map(keyword_map)
    df["correct"] = df.apply(
        lambda r: is_correct(r["raw_output"], r["expected_keywords"]), axis=1
    )
    df["difficulty"] = df["prompt_id"].apply(extract_difficulty)

    grouped = df.groupby(
        ["model", "config_name", "difficulty"], observed=True
    )["correct"].mean().reset_index()

    table = grouped.pivot_table(
        index="config_name", columns=["model", "difficulty"],
        values="correct", observed=True
    ).reindex(CONFIG_ORDER)

    print("\n=== Hallucination Table (accuracy, 0-1, per difficulty) ===")
    print(table.round(3))
    table.to_csv(os.path.join(RESULTS_DIR, "eval_hallucination_table.csv"))

    difficulties = ["easy", "medium", "difficult"]
    models = sorted(df["model"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, diff in zip(axes, difficulties):
        sub = grouped[grouped["difficulty"] == diff]
        pivot = sub.pivot_table(
            index="config_name", columns="model", values="correct", observed=True
        ).reindex(CONFIG_ORDER)
        pivot.plot(kind="bar", ax=ax, legend=(diff == difficulties[0]))
        ax.set_title(f"Hallucination: {diff}")
        ax.set_xlabel("Config")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Accuracy (0-1)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot_hallucination.png"))
    plt.close()

    return table


# ---------------------------------------------------------------------------
# 3. STRUCTURE (JSON validity only)
# ---------------------------------------------------------------------------

def is_valid_json(output):
    try:
        json.loads(str(output).strip())
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def eval_structure():
    df = load_csv("results_structure.csv")
    df["valid_json"] = df["raw_output"].apply(is_valid_json)

    # Detailed table: per config, per model, per prompt
    detailed = df.groupby(
        ["model", "config_name", "prompt_id"], observed=True
    )["valid_json"].mean().reset_index()

    table = detailed.pivot_table(
        index="config_name", columns=["model", "prompt_id"],
        values="valid_json", observed=True
    ).reindex(CONFIG_ORDER)

    print("\n=== Structure Table (JSON validity, 0-1, per prompt) ===")
    print(table.round(3))
    table.to_csv(os.path.join(RESULTS_DIR, "eval_structure_table.csv"))

    # Plot: overall average validity per model per config (keeps plot readable)
    overall = df.groupby(
        ["model", "config_name"], observed=True
    )["valid_json"].mean().reset_index()
    pivot = overall.pivot_table(
        index="config_name", columns="model", values="valid_json", observed=True
    ).reindex(CONFIG_ORDER)

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_title("Structure: Overall JSON Validity (avg of all JSON prompts)")
    ax.set_ylabel("Valid JSON rate (0-1)")
    ax.set_xlabel("Config")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot_structure.png"))
    plt.close()

    return table


# ---------------------------------------------------------------------------

def main():
    eval_determinism()
    eval_hallucination()
    eval_structure()
    print("\nDone. Tables saved as CSV and plots saved as PNG inside 'results/'.")


if __name__ == "__main__":
    main()
