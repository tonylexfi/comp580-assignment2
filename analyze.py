"""Tables and plots from the rows run.py recorded.

    python3 analyze.py --datasets assignment2/datasets/tickets assignment2/datasets/hosts

Writes <out>/tables.md and four figures. The threshold study is a replay, not a new agent run: it
walks the recorded baseline run in `seq` order, asks policy.py at each threshold whether it would
have reused an answer, grades every reused answer with the dataset's verify.py and keeps the
baseline outcome for the tasks the agent would still have run.

    python3 analyze.py --offline --datasets assignment2/datasets/tickets assignment2/datasets/hosts

needs no agent run and no API key: it writes <out>/offline.md and offline_threshold.png, the reuse
decisions policy.py takes from history.jsonl alone (graded with verify.py) and what content.py saves
when every file of a scenario is read once.
"""

import argparse
import glob
import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import content
import policy
import run

CONFIGS = list(run.CONFIGS)
THRESHOLDS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COLOR = {"baseline": "#898781", "task": "#2a78d6", "content": "#eb6834", "combined": "#1baf7a"}
MARKER = {"baseline": "D", "task": "o", "content": "s", "combined": "^"}
SURFACE, INK, SECONDARY, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 9,
    "text.color": INK, "axes.labelcolor": SECONDARY, "axes.edgecolor": AXIS, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": SECONDARY, "ytick.labelcolor": SECONDARY,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def load(results_dir, name):
    """{configuration: rows in seq order}. A rerun appends, so the last row of a task wins."""
    table = {}
    for config in CONFIGS:
        rows = {row["tid"]: row for row in run.read_rows(os.path.join(results_dir, name, config + ".jsonl"))}
        if rows:
            table[config] = sorted(rows.values(), key=lambda row: row["seq"])
    return table


def summarise(rows):
    total = lambda key: sum(row.get(key) or 0 for row in rows)
    index = rows[0]["index_seconds"]
    return {
        "tasks": len(rows), "passed": total("passed"), "accuracy": 100 * total("passed") / len(rows),
        "reused": total("reused"), "wrong": sum(row["reused"] and not row["passed"] for row in rows),
        "tool_calls": total("tool_calls"), "model_requests": total("model_requests"),
        "input_tokens": total("input_tokens"), "seconds": total("seconds") + index,
        "minhash_seconds": total("minhash_seconds") + index,
        "content_seconds": sum(row["content"]["seconds"] for row in rows if row.get("content")),
        "hidden": sum("hidden" in call for row in rows for call in row.get("tools", [])),
    }


def saving(base, value):
    return 100 * (base - value) / base if base else 0.0


def grade(dataset_dir, tid, answer, graded):
    key = (dataset_dir, tid, json.dumps(answer, sort_keys=True))
    if key not in graded:
        with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
            json.dump(answer, handle)
            handle.flush()
            graded[key] = run.verify(dataset_dir, tid, handle.name)
    return graded[key]


def replay(dataset_dir, baseline, threshold, validate, graded):
    """Task-level reuse at one threshold, replayed over the recorded baseline run."""
    reuse = policy.Policy(os.path.join(dataset_dir, "env"), threshold=threshold, validate=validate)
    tasks = {task["tid"]: task for task, _ in run.load_tasks(dataset_dir)}
    passed = reused = wrong = tokens = 0
    for row in baseline:
        task = tasks[row["tid"]]
        answer = reuse.lookup(task)[0]
        if answer is None:
            ok = row["passed"]
            tokens += row.get("input_tokens", 0)
            if ok:
                reuse.add(task, row["answer"])
        else:
            ok = grade(dataset_dir, row["tid"], answer, graded)
            reused += 1
            wrong += not ok
        passed += ok
    base_tokens = sum(row.get("input_tokens", 0) for row in baseline)
    return {"accuracy": 100 * passed / len(baseline), "reused": reused, "wrong": wrong,
            "saved": saving(base_tokens, tokens)}


def write_tables(path, stats, sweeps, defaults):
    lines = ["# Results", ""]
    header = ("| configuration | accuracy | reused (wrong) | tool calls | model requests | input tokens | tokens saved "
              "| time (s) | time saved | MinHash (s) | content (s) |")
    for name, by_config in stats.items():
        base = by_config["baseline"]
        lines += ["## %s (%d tasks)" % (name, base["tasks"]), "", header, "|" + "---|" * 11]
        for config, s in by_config.items():
            lines.append("| %s | %.1f%% (%d/%d) | %d (%d) | %d | %d | %d | %.1f%% | %.1f | %.1f%% | %.3f | %.3f |" % (
                config, s["accuracy"], s["passed"], s["tasks"], s["reused"], s["wrong"], s["tool_calls"],
                s["model_requests"], s["input_tokens"], saving(base["input_tokens"], s["input_tokens"]), s["seconds"],
                saving(base["seconds"], s["seconds"]), s["minhash_seconds"], s["content_seconds"]))
        lines.append("")
    lines += ["## All datasets", "", header, "|" + "---|" * 11]
    for config in CONFIGS:
        rows = [by_config[config] for by_config in stats.values() if config in by_config]
        s = {key: sum(row[key] for row in rows) for key in rows[0]}
        base = {key: sum(by_config["baseline"][key] for by_config in stats.values() if config in by_config)
                for key in ("input_tokens", "seconds")}
        lines.append("| %s | %.1f%% (%d/%d) | %d (%d) | %d | %d | %d | %.1f%% | %.1f | %.1f%% | %.3f | %.3f |" % (
            config, 100 * s["passed"] / s["tasks"], s["passed"], s["tasks"], s["reused"], s["wrong"], s["tool_calls"],
            s["model_requests"], s["input_tokens"], saving(base["input_tokens"], s["input_tokens"]), s["seconds"],
            saving(base["seconds"], s["seconds"]), s["minhash_seconds"], s["content_seconds"]))
    hidden = sum(s["hidden"] for by_config in stats.values() for s in by_config.values())
    lines += ["", "Recorded tool calls that mention `hidden`: %d." % hidden, "",
              "## Threshold replay over the baseline run", "",
              "Each cell: accuracy, tasks reused (wrong reuses), input tokens saved. `*` marks the default threshold.", ""]
    for name, sweep in sweeps.items():
        lines += ["### %s" % name, "", "| threshold | similarity + validity + agreement | similarity only |", "|---|---|---|"]
        for threshold in THRESHOLDS:
            cells = ["%.1f%%, %d (%d), %.1f%%" % (r["accuracy"], r["reused"], r["wrong"], r["saved"])
                     for r in (sweep[True][threshold], sweep[False][threshold])]
            mark = "*" if abs(threshold - defaults[name]) < 1e-9 else ""
            lines.append("| %g%s | %s | %s |" % (threshold, mark, cells[0], cells[1]))
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def plot_accuracy_vs_savings(path, stats):
    """One panel per optimisation, one labelled point per dataset; the origin is the baseline."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for ax, config in zip(axes, CONFIGS[1:]):
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.axvline(0, color=AXIS, linewidth=1)
        for name, by_config in stats.items():
            if config not in by_config:
                continue
            base, s = by_config["baseline"], by_config[config]
            x, y = saving(base["input_tokens"], s["input_tokens"]), s["accuracy"] - base["accuracy"]
            ax.scatter(x, y, s=48, color=COLOR[config], marker=MARKER[config], edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=SECONDARY)
        ax.set_title({"task": "Task-level reuse", "content": "Content-level reuse", "combined": "Combined"}[config])
        ax.set_xlabel("input tokens saved vs. baseline (%)")
    axes[0].set_ylabel("accuracy change vs. baseline (points)")
    figure.suptitle("Accuracy versus token savings", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_threshold(path, sweeps, defaults, note, baseline=None,
                   panels=(("accuracy", "accuracy (%)"), ("saved", "input tokens saved (%)"))):
    """Per dataset: the two `panels` measures (upper, lower) against the similarity threshold."""
    names = list(sweeps)
    columns = min(4, len(names))
    blocks = -(-len(names) // columns)
    figure, axes = plt.subplots(2 * blocks, columns, figsize=(2.7 * columns + 0.6, 4.6 * blocks + 0.8), sharex=True,
                                sharey="row", squeeze=False)
    series = [(True, "similarity + validity + agreement (policy.py)", COLOR["task"], "o"),
              (False, "similarity only", COLOR["content"], "s")]
    for ax in axes.flat[:]:
        ax.set_visible(False)
    for position, name in enumerate(names):
        block, column = divmod(position, columns)
        for row, (key, label) in enumerate(panels):
            ax = axes[2 * block + row][column]
            ax.set_visible(True)
            ax.axvline(defaults[name], color=MUTED, linewidth=1, linestyle=":")
            if row == 0:
                ax.set_title(name)
                if baseline:
                    ax.axhline(baseline[name], color=MUTED, linewidth=1, linestyle="--", label="baseline (no reuse)")
            for validate, legend, color, marker in series:
                ax.plot(THRESHOLDS, [sweeps[name][validate][t][key] for t in THRESHOLDS], color=color, marker=marker,
                        markersize=4, label=legend)
            ax.set_ylim(-4, 104)
            ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
            ax.tick_params(labelbottom=row == 1)
            if column == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("similarity threshold")
    figure.suptitle("Effect of the similarity threshold on task-level reuse\n", x=0.01, ha="left", fontweight="bold")
    figure.text(0.01, 0.955 if blocks > 1 else 0.92, note + " Dotted vertical line: the default threshold.",
                color=SECONDARY, va="top")
    figure.tight_layout(rect=(0, 0, 1, 0.94 if blocks > 1 else 0.9))
    figure.legend(*axes[0][0].get_legend_handles_labels(), loc="upper left", ncol=3,
                  bbox_to_anchor=(0.01, 0.94 if blocks > 1 else 0.89))
    figure.savefig(path)
    plt.close(figure)


def plot_datasets(path, stats):
    """Four measures, one panel each, four configurations side by side per dataset."""
    names = list(stats)
    per_task = lambda key: (lambda s: s[key] / s["tasks"])
    panels = [("Accuracy (%)", lambda s: s["accuracy"]), ("Input tokens per task (thousands)", lambda s: s["input_tokens"] / s["tasks"] / 1000),
              ("Tool calls per task", per_task("tool_calls")), ("Model requests per task", per_task("model_requests")),
              ("Completion time per task (s)", per_task("seconds"))]
    figure, axes = plt.subplots(len(panels), 1, figsize=(max(7, 1.25 * len(names) + 1), 2.1 * len(panels)), sharex=True)
    width = 0.19
    for ax, (title, measure) in zip(axes, panels):
        for offset, config in enumerate(CONFIGS):
            xs = [i + (offset - 1.5) * (width + 0.02) for i, name in enumerate(names) if config in stats[name]]
            ys = [measure(stats[name][config]) for name in names if config in stats[name]]
            ax.bar(xs, ys, width, color=COLOR[config], label=config)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(range(len(names)), names)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.01, 0.955), ncol=4)
    figure.suptitle("Performance across datasets", x=0.01, y=1.0, ha="left", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(path)
    plt.close(figure)


def plot_overhead(path, stats):
    """Seconds of reuse machinery against seconds of completion time saved, per dataset (log scale)."""
    names = list(stats)[::-1]
    overhead = {"task": lambda s: s["minhash_seconds"], "content": lambda s: s["content_seconds"],
                "combined": lambda s: s["minhash_seconds"] + s["content_seconds"]}
    titles = {"task": "Task-level: MinHash index + lookups", "content": "Content-level: folding tool outputs",
              "combined": "Combined: both"}
    figure, axes = plt.subplots(1, 3, figsize=(12, 0.36 * len(names) + 2.2), sharex=True, sharey=True)
    for ax, config in zip(axes, CONFIGS[1:]):
        for y, name in enumerate(names):
            if config not in stats[name]:
                continue
            cost = max(overhead[config](stats[name][config]), 1e-3)
            saved = stats[name]["baseline"]["seconds"] - stats[name][config]["seconds"]
            ax.scatter(cost, y, s=48, color=COLOR["baseline"], marker="D", zorder=3)
            if saved > 0:
                ax.plot([cost, saved], [y, y], color=AXIS, linewidth=1, zorder=1)
                ax.scatter(saved, y, s=48, color=COLOR[config], marker=MARKER[config], zorder=3)
            else:
                ax.annotate("no time saved (%.0f s slower)" % -saved, (cost, y), xytext=(8, -3),
                            textcoords="offset points", fontsize=8, color=SECONDARY)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: "%g" % value))
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_title(titles[config])
        ax.set_xlabel("seconds over the whole dataset (log scale)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), names)
    handles = [plt.Line2D([], [], linestyle="", marker="D", color=COLOR["baseline"], label="overhead")]
    handles += [plt.Line2D([], [], linestyle="", marker=MARKER[config], color=COLOR[config],
                           label="time saved vs. baseline (%s)" % config) for config in CONFIGS[1:]]
    figure.suptitle("Overhead versus completion time saved", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=4, handletextpad=0.2)
    figure.savefig(path)
    plt.close(figure)


def history_reuse(dataset_dir, threshold, validate, graded):
    """Reuse decisions taken from history.jsonl alone, as percentages of the incoming tasks."""
    reuse = policy.Policy(os.path.join(dataset_dir, "env"), threshold=threshold, validate=validate)
    tasks = run.load_tasks(dataset_dir)
    reused = wrong = 0
    for task, _ in tasks:
        answer = reuse.lookup(task)[0]
        if answer is not None:
            reused += 1
            wrong += not grade(dataset_dir, task["tid"], answer, graded)
    return {"tasks": len(tasks), "reused": reused, "wrong": wrong,
            "reused_share": 100 * reused / len(tasks), "wrong_share": 100 * wrong / len(tasks)}


def scenario_folding(dataset_dir):
    """Every file of every scenario read once through content.py, with a fresh cache per scenario."""
    totals = {"outputs": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}
    for scenario in sorted(glob.glob(os.path.join(dataset_dir, "env", "scenarios", "*"))):
        cache = content.ContentCache()
        for path in sorted(glob.glob(os.path.join(scenario, "**", "*"), recursive=True)):
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as handle:
                    numbered = "\n".join("%d\t%s" % pair for pair in enumerate(handle.read().splitlines(), 1))
                cache.fold("read_file(%s)" % os.path.relpath(path, scenario), numbered)
        for key in totals:
            totals[key] += cache.stats[key]
    return totals


def offline(dataset_dirs, out_dir):
    sweeps, defaults, graded = {}, {}, {}
    lines = ["# Offline checks (no agent run)", "", "## Task-level reuse from history alone", "",
             "Each cell: incoming tasks answered by reuse (of which wrong, graded with verify.py). `*` marks the "
             "default threshold.", ""]
    folding = ["## Content-level reuse over the scenario files", "",
               "| dataset | files | folded | characters in | characters shown | saved | overhead per file (ms) |",
               "|" + "---|" * 7]
    for dataset_dir in dataset_dirs:
        name = os.path.basename(dataset_dir)
        defaults[name] = policy.Policy(os.path.join(dataset_dir, "env")).threshold
        sweeps[name] = {validate: {t: history_reuse(dataset_dir, t, validate, graded) for t in THRESHOLDS}
                        for validate in (True, False)}
        tasks = sweeps[name][True][THRESHOLDS[0]]["tasks"]
        lines += ["### %s (%d tasks)" % (name, tasks), "",
                  "| threshold | similarity + validity + agreement | similarity only |", "|---|---|---|"]
        for threshold in THRESHOLDS:
            cells = ["%d (%d)" % (r["reused"], r["wrong"]) for r in (sweeps[name][True][threshold], sweeps[name][False][threshold])]
            mark = "*" if abs(threshold - defaults[name]) < 1e-9 else ""
            lines.append("| %g%s | %s | %s |" % (threshold, mark, cells[0], cells[1]))
        lines.append("")
        fold = scenario_folding(dataset_dir)
        if fold["outputs"]:
            folding.append("| %s | %d | %d | %d | %d | %.1f%% | %.1f |" % (
                name, fold["outputs"], fold["folded"], fold["chars_in"], fold["chars_out"],
                saving(fold["chars_in"], fold["chars_out"]), 1000 * fold["seconds"] / fold["outputs"]))
        print("checked %s" % name)
    with open(os.path.join(out_dir, "offline.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines + folding) + "\n")
    plot_threshold(os.path.join(out_dir, "offline_threshold.png"), sweeps, defaults, "Reuse from history.jsonl alone, no agent run.",
                   panels=(("reused_share", "answered by reuse (% of tasks)"), ("wrong_share", "wrong reuses (% of tasks)")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", required=True, help="the dataset directories given to run.py")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="report")
    parser.add_argument("--offline", action="store_true", help="only the checks that need no agent run")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.offline:
        return offline([os.path.abspath(path) for path in args.datasets], args.out)
    stats, sweeps, defaults, graded = {}, {}, {}, {}
    for dataset_dir in map(os.path.abspath, args.datasets):
        name = os.path.basename(dataset_dir)
        rows = load(args.results, name)
        if "baseline" not in rows:
            print("no baseline rows for %s, skipped" % name)
            continue
        stats[name] = {config: summarise(rows[config]) for config in rows}
        defaults[name] = policy.Policy(os.path.join(dataset_dir, "env")).threshold
        sweeps[name] = {validate: {t: replay(dataset_dir, rows["baseline"], t, validate, graded) for t in THRESHOLDS}
                        for validate in (True, False)}
        print("analysed %s" % name)
    write_tables(os.path.join(args.out, "tables.md"), stats, sweeps, defaults)
    plot_accuracy_vs_savings(os.path.join(args.out, "accuracy_vs_savings.png"), stats)
    plot_threshold(os.path.join(args.out, "threshold.png"), sweeps, defaults, "Replay of the baseline run.",
                   baseline={name: by_config["baseline"]["accuracy"] for name, by_config in stats.items()})
    plot_datasets(os.path.join(args.out, "datasets.png"), stats)
    plot_overhead(os.path.join(args.out, "overhead.png"), stats)


if __name__ == "__main__":
    main()
