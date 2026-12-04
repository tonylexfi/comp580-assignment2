"""Run the agent on a dataset under one of four configurations and record one JSON line per task.

    python3 run.py --datasets assignment2/datasets/tickets assignment2/datasets/hosts --jobs 8

baseline   the Spartacus agent as provided
task       policy.py answers verified duplicates before the agent is invoked
content    content.py folds repeated tool outputs while the agent runs
combined   both

Each task runs in a fresh directory outside the repository that holds only what the dataset's env/
provides, so the agent never sees hidden/. Tasks run in `seq` order; an answer is indexed for reuse
only after verify.py has passed it. Results go to <out>/<dataset>/<config>.jsonl and a rerun resumes.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import content
import policy

MODEL = "gemini-3.5-flash-lite"         # the assignment's model; --model picks another
DEEPSEEK_BASE = "https://api.deepseek.com/v1"
PROMPT = ("Read INSTRUCTIONS.md in the current directory, solve the task in task.json and write "
          "the answer to answer.json.")
CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "combined": (True, True)}
ATTEMPTS = 3            # agent runs per task when the model API fails, not when the answer is wrong


def make_workdir(env_dir, task_path, task):
    """A directory with INSTRUCTIONS.md, history.jsonl (and db.json), task.json and the task's scenario files."""
    work = tempfile.mkdtemp(prefix="task-")
    for name in os.listdir(env_dir):
        if os.path.isfile(os.path.join(env_dir, name)):
            shutil.copy(os.path.join(env_dir, name), work)
    shutil.copy(task_path, os.path.join(work, "task.json"))
    scenarios = os.path.join(env_dir, "scenarios")
    if os.path.isdir(scenarios):
        for name in os.listdir(scenarios):
            if policy.norm_code(name) == policy.norm_code(task.get("scenario")):
                shutil.copytree(os.path.join(scenarios, name), work, dirs_exist_ok=True)
    return work


def set_model(name):
    """Use `name` for every agent run in this process. A DeepSeek model goes through the harness's own
    OpenAI-compatible backend, pointed at DeepSeek's endpoint and given DEEPSEEK_API_KEY."""
    global MODEL
    MODEL = name
    if name.startswith("deepseek"):
        from spartacus import config, models
        config.load()
        if not os.environ.get("DEEPSEEK_API_KEY"):
            raise RuntimeError("No API key for deepseek: set DEEPSEEK_API_KEY (or put it in %s)." % config.CONFIG_PATH)
        os.environ["OPENAI_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
        models.PROVIDERS["openai"]["base"] = DEEPSEEK_BASE
        MODEL = "openai:" + name


def run_agent(work, fold):
    """Run the harness in `work`; return its request, tool-call and token counts (and folding statistics)."""
    from spartacus import Harness
    row = {"model": MODEL, "model_requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "tools": []}

    def on_event(kind, payload):
        if kind == "assistant":
            row["model_requests"] += 1
            row["input_tokens"] += payload["usage"]["input"]
            row["output_tokens"] += payload["usage"]["output"]
        elif kind == "tool_start":
            row["tool_calls"] += 1
            row["tools"].append(("%s %s" % (payload["name"], json.dumps(payload["args"])))[:160])

    cache = content.ContentCache() if fold else None
    extra_tools = content.reuse_tools(work, cache) if fold else None
    Harness(workdir=work, model=MODEL, extra_tools=extra_tools, on_event=on_event,
            enable_subagents=False, persist=False).run(PROMPT)
    if fold:
        row["content"] = cache.stats
    return row


def verify(dataset_dir, tid, answer_path):
    """The dataset's own verifier, run as provided: exit status 0 means the answer passed."""
    command = [sys.executable, os.path.join(dataset_dir, "verify.py"), "--tid", tid, "--answer", answer_path]
    return subprocess.run(command, capture_output=True).returncode == 0


def run_task(dataset_dir, task_path, task, fold, reuse):
    env_dir = os.path.join(dataset_dir, "env")
    answer_path = lambda work: os.path.join(work, "answer.json")
    row = {"tid": task["tid"], "seq": task["seq"], "reused": False, "minhash_seconds": 0.0}
    work = make_workdir(env_dir, task_path, task)
    if reuse:
        started = time.perf_counter()
        answer, row["source"], row["similarity"] = reuse.lookup(task)
        row["minhash_seconds"] = time.perf_counter() - started
        if answer is not None:
            row["reused"] = True
            with open(answer_path(work), "w", encoding="utf-8") as handle:
                json.dump(answer, handle)
    for attempt in range(0 if row["reused"] else ATTEMPTS):
        started = time.perf_counter()
        try:
            row.update(run_agent(work, fold), error=None)
        except Exception as error:      # the model API gave up: start over in a clean directory
            row["error"] = "%s: %s" % (type(error).__name__, error)
            shutil.rmtree(work)
            work = make_workdir(env_dir, task_path, task)
            time.sleep(30 * (attempt + 1))
            continue
        row["agent_seconds"] = time.perf_counter() - started
        break
    row["passed"] = verify(dataset_dir, task["tid"], answer_path(work))
    try:
        with open(answer_path(work), encoding="utf-8") as handle:
            row["answer"] = json.load(handle)
    except (OSError, ValueError):
        row["answer"] = None
    if reuse and row["passed"] and not row["reused"]:
        started = time.perf_counter()
        reuse.add(task, row["answer"])
        row["minhash_seconds"] += time.perf_counter() - started
    row["seconds"] = row["minhash_seconds"] + row.get("agent_seconds", 0.0)
    shutil.rmtree(work)
    return row


def load_tasks(dataset_dir):
    """[(task, path)] for the dataset's incoming tasks, in `seq` order."""
    tasks = []
    for path in glob.glob(os.path.join(dataset_dir, "env", "incoming", "*.json")):
        with open(path, encoding="utf-8") as handle:
            tasks.append((json.load(handle), path))
    return sorted(tasks, key=lambda pair: pair[0]["seq"])


def run_stream(dataset_dir, config, out_dir, limit, threshold, validate):
    """One dataset under one configuration, tasks in `seq` order; returns (passed, tasks)."""
    dataset_dir = os.path.abspath(dataset_dir)
    name = os.path.basename(dataset_dir)
    tasks = load_tasks(dataset_dir)[:limit]
    out_path = os.path.join(out_dir, name, config + ".jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {row["tid"]: row for row in read_rows(out_path) if not row.get("error")}
    task_reuse, fold = CONFIGS[config]
    reuse, index_seconds = None, 0.0
    if task_reuse:
        started = time.perf_counter()
        reuse = policy.Policy(os.path.join(dataset_dir, "env"), threshold=threshold, validate=validate)
        index_seconds = time.perf_counter() - started
    passed = 0
    with open(out_path, "a", encoding="utf-8") as out:
        for task, path in tasks:
            row = done.get(task["tid"])
            if row is None:
                row = run_task(dataset_dir, path, task, fold, reuse)
                row.update(dataset=name, config=config, index_seconds=index_seconds)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print("%-10s %-9s %s %s %s %5.1fs" % (name, config, task["tid"], "pass" if row["passed"] else "FAIL",
                                                      "reused" if row["reused"] else "agent ", row["seconds"]), flush=True)
            elif reuse and row["passed"] and not row["reused"]:
                reuse.add(task, row["answer"])
            passed += row["passed"]
    return name, config, passed, len(tasks)


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", required=True, help="dataset directories (each has env/ and verify.py)")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--model", default=MODEL, help="model for the agent (default %(default)s)")
    parser.add_argument("--out", default="results")
    parser.add_argument("--jobs", type=int, default=1, help="(dataset, configuration) pairs to run at once")
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks of each dataset")
    parser.add_argument("--threshold", type=float, default=None, help="override the policy's similarity threshold")
    parser.add_argument("--no-validate", action="store_true", help="ablation: reuse on similarity alone")
    args = parser.parse_args()
    set_model(args.model)               # fails here, before any stream starts, if the key is missing
    streams = [(dataset, config) for dataset in args.datasets for config in args.configs]
    with concurrent.futures.ProcessPoolExecutor(args.jobs, initializer=set_model, initargs=(args.model,)) as pool:
        futures = [pool.submit(run_stream, dataset, config, args.out, args.limit, args.threshold, not args.no_validate)
                   for dataset, config in streams]
        for future in concurrent.futures.as_completed(futures):
            print("done: %-10s %-9s %d/%d passed" % future.result(), flush=True)


if __name__ == "__main__":
    main()
