"""
Phase 1 — FalconCode preprocessing (faithful port of Preprocessing_Falcon.py).

The original Preprocessing_Falcon.py reads two CSVs that are not on this machine:
  * cleaned_code.csv      -> we read the local FalconCode "submitted" parquet instead
  * cleaned_questions.csv -> we reconstruct it from the parquet 'concepts' column

Everything else (label heuristic, 30-task window, trimming, filters) is reproduced
EXACTLY so the output Datasets/falcon.pkl and Datasets/falcon/cleaned_questions.csv
are consumed unchanged by the original Data/choosedataset.py in Phase 3.

Outputs (written inside PTM_Main/, which is the CWD for later phases):
  Datasets/falcon/cleaned_questions.csv   (reconstructed question + concept table)
  Datasets/falcon.pkl                     (the preprocessed student-task frame)
"""
import os
import re
import sys
import json
import glob
import time
import numpy as np
import pandas as pd

# The project path contains Persian characters; force UTF-8 so print() never
# crashes on the Windows console/pipe (default cp1252 can't encode them).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))          # PTM_Main/
ROOT = os.path.dirname(HERE)                               # project root
SUBMITTED = os.path.join(ROOT, "Dataset", "falcon_code_pilot", "data", "submitted")
CONCEPTS_JSON = os.path.join(HERE, "programing_concepts.json")
DATASETS = os.path.join(HERE, "Datasets")
QUESTIONS_CSV = os.path.join(DATASETS, "falcon", "cleaned_questions.csv")
FALCON_PKL = os.path.join(DATASETS, "falcon.pkl")

# The 20 raw concept indicator columns, flattened in the order of
# programing_concepts.json["falcon"] (LogicOperations is intentionally empty).
RAW_CONCEPTS = [
    "conditional",
    "loop_counting", "loop_until", "loop_elements", "loop_nested",
    "stat_calculate", "assignment",
    "input_str", "input_cast", "output",
    "list", "list_2d",
    "file_read", "file_write",
    "function_call", "function_def", "function_return",
    "dictionary",
    "tuple", "item_set",
]

# Columns needed from each parquet shard.
NEEDED_COLS = ["student_id", "course_id", "problem_id", "timestamp", "score",
               "source_code", "type", "prompt", "testcase", "max_score", "concepts"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def concept_set(arr):
    """Return the set of concept names for one parquet 'concepts' cell."""
    if arr is None:
        return set()
    if isinstance(arr, float) and np.isnan(arr):
        return set()
    if isinstance(arr, np.ndarray) and arr.size == 0:
        return set()
    return set(arr)


def union_concepts(series):
    s = set()
    for a in series:
        s |= concept_set(a)
    return s


def read_submissions():
    shards = sorted(glob.glob(os.path.join(SUBMITTED, "*.parquet")))
    log(f"reading {len(shards)} parquet shards ...")
    frames = [pd.read_parquet(s, columns=NEEDED_COLS) for s in shards]
    df = pd.concat(frames, ignore_index=True)
    del frames
    log(f"total submission rows: {len(df)}")
    log(f"course_id values: {sorted(df['course_id'].unique().tolist())}")
    return df


def flag_empty_code(df):
    """The original drops score==-1 (no clean code). The parquet encodes the same
    case as an empty source_code, so we set score=-1 for those rows; the original
    -1 filter below then drops them exactly as before."""
    empty = df["source_code"].str.strip() == ""
    n = int(empty.sum())
    log(f"empty/whitespace source_code rows (mapped to score=-1): {n}")
    df.loc[empty, "score"] = -1
    return df


def build_questions(df):
    """Reconstruct cleaned_questions.csv: one row per (course_id, problem_id)."""
    log("building question/concept table ...")
    q = df.groupby(["course_id", "problem_id"]).agg(
        type=("type", "first"),
        prompt=("prompt", "first"),
        testcase=("testcase", "first"),
        max_score=("max_score", "first"),
        all_concepts=("concepts", union_concepts),
    ).reset_index()

    q = q.rename(columns={"problem_id": "id"})
    q["name"] = q["id"]  # title column (unused by the code, kept for structure)

    for rc in RAW_CONCEPTS:
        q[rc] = q["all_concepts"].apply(lambda s: int(rc in s))
    q = q.drop(columns=["all_concepts"])

    # Fixed column order: 7 metadata columns, then 20 concept columns.
    meta = ["id", "course_id", "name", "type", "prompt", "testcase", "max_score"]
    q = q[meta + RAW_CONCEPTS]

    unseen = [c for c in RAW_CONCEPTS if q[c].sum() == 0]
    log(f"problems (course_id, id) pairs: {len(q)}")
    log(f"concept columns never observed in data: {unseen}")
    return q


def compute_percentiles_and_labels(df):
    percentiles = (df.groupby("problem_id")["num_snapshots"]
                     .apply(lambda x: np.percentile(x, 75))
                     .reset_index())
    percentiles.columns = ["problem_id", "75th_percentile"]
    df = df.merge(percentiles, on="problem_id")
    df = df[df["type"] != "project"]
    df["below_75th_percentile"] = df["num_snapshots"] <= df["75th_percentile"]
    df["correct_eventually"] = df["max_score_x"] >= 100
    df["Label"] = df["correct_eventually"] & df["below_75th_percentile"]
    return df


def trim_after_max(score, snapshots, serverTimestamp):
    max_index = score.index(max(score))
    return score[:max_index + 1], snapshots[:max_index + 1], serverTimestamp[:max_index + 1]


def create_df(df, questions):
    # Clean question prompts (identical to the original).
    questions["prompt"] = questions["prompt"].apply(
        lambda x: x.split("PROBLEM STATEMENT:")[-1] if "PROBLEM STATEMENT:" in x else x)
    questions["prompt"] = questions["prompt"].apply(
        lambda text: re.sub(r"\bPROBLEM STATEMENT: \b", "", text).strip())

    df["problem_id"] = df["problem_id"].apply(lambda x: x.lower())
    questions["id"] = questions["id"].apply(lambda x: x.lower())

    # Chronological ordering, then collapse to one row per (student, course, problem).
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S")
    df = df.sort_values("timestamp", ascending=True)
    log("grouping submissions per (student, course, problem) ...")
    df = df.groupby(["student_id", "course_id", "problem_id"]).agg(
        ServerTimestamp=("timestamp", list),
        score=("score", list),
        source_code=("source_code", list),
    ).reset_index()
    log(f"submission groups: {len(df)}")

    # Keep only snapshots up to and including the first time max score was reached.
    log("trimming snapshots after first max score ...")
    trimmed = [trim_after_max(s, c, t)
               for s, c, t in zip(df["score"], df["source_code"], df["ServerTimestamp"])]
    df["score"], df["source_code"], df["ServerTimestamp"] = zip(*trimmed)
    df["start_time"] = [i[0] for i in df["ServerTimestamp"]]
    df["end_time"] = [i[-1] for i in df["ServerTimestamp"]]
    df["max_score"] = [max(i) for i in df["score"]]
    df["num_snapshots"] = df["source_code"].apply(lambda x: len(x))

    # Valid students: drop students with >30 "no code" scores across their first 31 tasks,
    # then drop any task row whose (trimmed) score list still contains -1.
    a = df.groupby(["student_id", "course_id"]).agg(
        problem_id=("problem_id", list),
        score=("score", list),
        question_num=("problem_id", "size"),
    ).reset_index()
    valid_students = set(
        a[~a["score"].apply(
            lambda x: sum([item == -1 for sublist in x[:31] for item in sublist]) > 30)]["student_id"]
    )
    before = len(df)
    df = df[df["student_id"].isin(valid_students)]
    df = df[df["score"].apply(lambda x: -1 not in x)]
    log(f"valid_students kept: {len(valid_students)}; rows after -1 filter: {len(df)} (dropped {before - len(df)})")

    # Join question metadata (type, prompt) and max_score_x.
    df = df.merge(questions, left_on=["course_id", "problem_id"],
                  right_on=["course_id", "id"])[
        ["student_id", "course_id", "problem_id", "score", "source_code",
         "max_score_x", "end_time", "num_snapshots", "type", "prompt"]]
    df = compute_percentiles_and_labels(df)

    # Early (tasks 1..30) vs late (tasks 31..50) split.
    df_sorted = df.sort_values(by=["student_id", "end_time"])
    df_sorted["row_number"] = df_sorted.groupby(["student_id", "course_id"]).cumcount() + 1

    df_early = df_sorted[df_sorted["row_number"] <= 30]
    df_early = df_early.groupby(["student_id", "course_id"]).agg(
        prev_tasks_id=("problem_id", lambda s: s.astype(str).tolist()),
        prev_tasks=("source_code", list),
        prev_scores=("score", list),
        num_tasks=("problem_id", "size"),
        prev_labels=("Label", list),
    ).reset_index()

    df_late = df_sorted[(df_sorted["row_number"] > 30) & (df_sorted["row_number"] <= 50)]
    df_late = df_late.merge(df_early, how="left", on=["student_id", "course_id"])
    final_df = df_late[df_late["num_tasks"] == 30]

    final_df = final_df.rename(columns={
        "problem_id": "new_task_id",
        "max_score_x": "max_score",
        "prompt": "new_task",
    })
    # Invert labels: 1 = struggling, 0 = not struggling.
    final_df["prev_labels"] = final_df["prev_labels"].apply(lambda x: [not i for i in x])
    final_df["Label"] = final_df["Label"].apply(lambda x: not x)

    return final_df[["student_id", "course_id", "new_task_id", "max_score", "new_task",
                     "prev_tasks_id", "prev_tasks", "prev_scores", "prev_labels", "Label"]]


def main():
    log("=== Phase 1: FalconCode preprocessing (faithful port) ===")
    os.makedirs(os.path.dirname(QUESTIONS_CSV), exist_ok=True)

    df = read_submissions()
    df = flag_empty_code(df)
    questions = build_questions(df)

    log("saving reconstructed cleaned_questions.csv ...")
    questions.to_csv(QUESTIONS_CSV, index=True)

    log("running faithful create_df ...")
    dfa_30 = create_df(df, questions)

    # Original main-script post-processing: keep 30..50 prior tasks, truncate to 30.
    dfa_30 = dfa_30[dfa_30["prev_scores"].apply(lambda x: (len(x) >= 30 and len(x) < 50))]
    dfa_30["prev_tasks"] = dfa_30["prev_tasks"].apply(lambda x: x[:30])
    dfa_30["prev_scores"] = dfa_30["prev_scores"].apply(lambda x: x[:30])
    dfa_30["prev_labels"] = dfa_30["prev_labels"].apply(lambda x: x[:30])
    dfa_30["prev_tasks_id"] = dfa_30["prev_tasks_id"].apply(lambda x: x[:30])

    log(f"final rows: {len(dfa_30)}")
    log(f"label value counts (1 = struggling):\n{dfa_30['Label'].value_counts().to_string()}")

    log(f"saving {FALCON_PKL} ...")
    dfa_30.to_pickle(FALCON_PKL)
    log(f"done. pickle bytes: {os.path.getsize(FALCON_PKL)}")

    # Sanity check: every referenced problem id must exist in the question table.
    q_ids = set(questions["id"].str.lower())
    prev_ids = set().union(*dfa_30["prev_tasks_id"].map(set))
    new_ids = set(dfa_30["new_task_id"].str.lower())
    missing = (prev_ids | new_ids) - q_ids
    log(f"sanity: prev/new task ids missing from question table: {len(missing)}")
    if missing:
        log(f"missing ids sample: {sorted(missing)[:10]}")
    log("=== Phase 1 complete ===")


if __name__ == "__main__":
    main()
