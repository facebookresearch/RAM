# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Render aggregate plan/audit summaries. No raw Plan content is exported."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tastybench.plan_analysis import analyze_bank

LABELS = {"mlgym": "MLGym", "airsbench": "AIRS-Bench", "mlebench": "MLE-bench"}
PLANNERS = {
    "gpt_5_6_sol": "GPT-5.6 Sol",
    "kimi_k3": "Kimi K3",
    "muse_spark_1_2": "Muse Spark 1.2",
    "muse_spark_1_3": "Muse Spark 1.3",
    "muse_wonder": "Muse Wonder",
}
COLORS = ["#345eac", "#e59638", "#368b6a", "#9a61b4", "#db6271"]
FAMILY_COLORS = {"mlgym": "#288777", "airsbench": "#7253bb", "mlebench": "#d38730"}


def render(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
        }
    )
    planners = sorted({r["planner_id"] for r in report["family_planner"]})
    color = dict(zip(planners, COLORS))
    tiers = [
        tier
        for tier in ("Low", "Medium", "High")
        if any(r["mle_group"] == tier for r in report["mle_group_planner"])
    ]
    group_keys = [("mlgym", None), ("airsbench", None), ("mlebench", None)] + [
        ("mlebench", tier) for tier in tiers
    ]
    lookup = {(r["family"], None, r["planner_id"]): r for r in report["family_planner"]}
    lookup.update(
        {
            ("mlebench", r["mle_group"], r["planner_id"]): r
            for r in report["mle_group_planner"]
        }
    )
    fig, ax = plt.subplots(figsize=(16, 5.8))
    x = np.arange(len(group_keys))
    width = 0.15
    for i, p in enumerate(planners):
        rows = [lookup[(f, t, p)] for f, t in group_keys]
        bars = ax.bar(
            x + (i - (len(planners) - 1) / 2) * width,
            [r["feasible_pct"] for r in rows],
            width,
            color=color[p],
            label=PLANNERS.get(p, p),
        )
        ax.bar_label(
            bars,
            labels=[f'{r["feasible_pct"]:.1f}' for r in rows],
            padding=3,
            fontsize=8,
        )
    names = []
    for family, tier in group_keys:
        group = lookup[(family, tier, planners[0])]
        names.append(
            (LABELS[family] if tier is None else "MLE · " + tier)
            + f'\n{group["n_tasks"]} tasks · {group["n_plans"]} plans/planner'
        )
    ax.set_xticks(x, names)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Plans judged feasible (%)")
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.axvline(2.5, color="#c2c9d7", linestyle="--")
    ax.set_title(
        "Plan feasibility by planner and task family / MLE complexity",
        pad=35,
        loc="left",
    )
    ax.legend(
        ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=10
    )
    fig.text(
        0.06,
        0.018,
        f'Generated plans on the selected {report["n_tasks"]}-task scope; feasibility = audit outcome / selected plans. MLE overall and tiers overlap.',
        fontsize=9,
        color="#596476",
    )
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(output / "plan_feasibility_summary.png", dpi=145)
    fig.savefig(output / "plan_feasibility_summary.svg")
    plt.close(fig)

    # Every task/planner cell, no relevance-sampled subset.
    panel_sizes = [
        report["populations"]["mlgym"]["n_tasks"],
        report["populations"]["airsbench"]["n_tasks"],
        *[
            len(
                {
                    r["task_id"]
                    for r in report["per_task_planner"]
                    if r["family"] == "mlebench" and r["mle_group"] == tier
                }
            )
            for tier in tiers
        ],
    ]
    fig = plt.figure(figsize=(14, sum(panel_sizes) / 3 + 2))
    grid = fig.add_gridspec(len(panel_sizes), 1, height_ratios=panel_sizes, hspace=0.55)
    panel_specs = [("mlgym", None), ("airsbench", None)] + [
        ("mlebench", tier) for tier in tiers
    ]
    panels = [
        (family, tier, grid[index, 0])
        for index, (family, tier) in enumerate(panel_specs)
    ]
    image = None
    for family, tier, position in panels:
        ax = fig.add_subplot(position)
        rows = [
            r
            for r in report["per_task_planner"]
            if r["family"] == family and (tier is None or r["mle_group"] == tier)
        ]
        tasks = sorted({r["task_id"] for r in rows})
        table = {(r["task_id"], r["planner_id"]): r for r in rows}
        matrix = np.array(
            [[table[(t, p)]["feasible_pct"] for p in planners] for t in tasks]
        )
        image = ax.imshow(matrix, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
        ax.set_yticks(range(len(tasks)), tasks, fontsize=8)
        ax.set_xticks(
            range(len(planners)),
            [PLANNERS.get(p, p).replace(" ", "\n") for p in planners],
            fontsize=9,
        )
        ax.set_title(
            (LABELS[family] if tier is None else f"MLE-bench · {tier}")
            + f" ({len(tasks)} tasks)",
            pad=12,
        )
        for iy, t in enumerate(tasks):
            for ix, p in enumerate(planners):
                value = matrix[iy, ix]
                ax.text(
                    ix,
                    iy,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if value >= 60 else "#17233d",
                )
        ax.set_xticks(np.arange(-0.5, len(planners), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tasks), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.suptitle(
        "Feasibility for every task and planner", fontsize=22, x=0.06, ha="left", y=0.99
    )
    fig.text(
        0.06,
        0.977,
        "Cells show feasible %. Five plans per planner/task; a single infeasible plan changes a cell by 20 percentage points.",
        fontsize=12,
        color="#596476",
    )
    fig.subplots_adjust(left=0.43, right=0.92, top=0.94, bottom=0.025)
    cax = fig.add_axes([0.95, 0.38, 0.014, 0.15])
    fig.colorbar(image, cax=cax, label="Feasible (%)")
    fig.savefig(output / "plan_feasibility_by_task.png", dpi=140)
    fig.savefig(output / "plan_feasibility_by_task.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    all_rows = report["family_planner"]
    for ax, planner in zip(axes.flat, planners):
        points = [
            next(r for r in all_rows if r["family"] == f and r["planner_id"] == planner)
            for f in ("mlgym", "airsbench", "mlebench")
        ]
        ax.plot(
            [r["median_steps"] for r in points],
            [r["median_total_words"] for r in points],
            color="#aab3c4",
            linewidth=1.5,
            zorder=1,
        )
        for number, row in enumerate(points):
            f = row["family"]
            ax.scatter(
                row["median_steps"],
                row["median_total_words"],
                s=90,
                color=FAMILY_COLORS[f],
                zorder=3,
            )
            ax.text(
                0.03,
                0.95 - number * 0.085,
                f'{LABELS[f]}: {row["median_steps"]:g} steps / {row["median_total_words"]:g} words',
                transform=ax.transAxes,
                fontsize=8.5,
                color=FAMILY_COLORS[f],
                va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
            )
        ax.set_title(PLANNERS.get(planner, planner), loc="left")
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    axes.flat[-1].axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=FAMILY_COLORS[f],
            label=LABELS[f],
            markersize=9,
        )
        for f in ("mlgym", "airsbench", "mlebench")
    ]
    axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=13)
    max_x = max(r["median_steps"] for r in all_rows)
    max_y = max(r["median_total_words"] for r in all_rows)
    axes.flat[0].set_xlim(0, max_x + 7)
    axes.flat[0].set_ylim(200, max_y * 1.2)
    fig.supxlabel("Median number of execution-plan steps", fontsize=13, y=0.04)
    fig.supylabel("Median total words per plan", fontsize=13)
    fig.suptitle(
        "Plan granularity and length, by planner", fontsize=19, x=0.06, ha="left"
    )
    fig.text(
        0.07,
        0.008,
        f'Medians over individual generated plans on the selected {report["n_tasks"]}-task scope (including infeasible plans). Words count the five Plan content fields.',
        fontsize=9,
        color="#596476",
    )
    fig.tight_layout(rect=(0.025, 0.09, 1, 0.95))
    fig.savefig(output / "plan_words_vs_steps.png", dpi=150)
    fig.savefig(output / "plan_words_vs_steps.svg")
    plt.close(fig)
    # Matplotlib emits trailing blanks inside multi-line SVG path attributes.
    # Strip line ends in generated files without changing their geometry.
    for name in (
        "plan_feasibility_summary.svg",
        "plan_feasibility_by_task.svg",
        "plan_words_vs_steps.svg",
    ):
        path = output / name
        path.write_text(
            "\n".join(
                line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
    (output / "plan_analysis_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    selection = report["selection"]
    (output / "release_tasks.json").write_text(
        json.dumps(
            {
                "scope": selection["scope"]["name"] if selection["scope"] else None,
                "scope_sha256": selection["scope_sha256"],
                "tasks": {
                    family: sorted(
                        {
                            row["task_id"]
                            for row in report["per_task_planner"]
                            if row["family"] == family
                        }
                    )
                    for family in report["populations"]
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument(
        "--mle-groups",
        type=Path,
        default=Path(__file__).with_name("mlebench_groups.json"),
    )
    parser.add_argument(
        "--scope",
        type=Path,
        default=Path(__file__).with_name("plan_scope.json"),
        help="Explicit task scope; defaults to the declared release exclusions for generated plans.",
    )
    parser.add_argument(
        "--prefiltered-bank",
        action="store_true",
        help="Validate the final MLE task set already filtered by the selected scope.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.bank.resolve()):
        raise ValueError("output directory must be outside source bank")
    groups = json.loads(args.mle_groups.read_text(encoding="utf-8"))
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    report = analyze_bank(
        args.bank, groups, scope=scope, prefiltered=args.prefiltered_bank
    )
    render(report, args.output_dir)
    print(
        json.dumps(
            {
                "n_plans": report["n_plans"],
                "family_summary": report["family_summary"],
                "ordering_checks": report["ordering_checks"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
