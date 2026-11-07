"""Offline belief figures from saved statistical summaries."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from .analysis import _pkey

_LABELS = {
    0.0: "Uncooperative ORCA",
    0.5: "Probabilistic ORCA",
    1.0: "Cooperative ORCA",
}
_COLORS = ("#0072B2", "#E69F00", "#009E73")


def plot(summary: dict[str, Any], output: Path) -> list[Path]:
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        raise RuntimeError("Belief figures require matplotlib (bira-mppi[plot]).") from error
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    probabilities = summary["probabilities"]
    primary = str(summary["primary_checkpoint"])
    cohort = summary["learning_curve"]["cohort"]
    prior = summary["prior"]
    artifacts = []

    def save(figure: Any, stem: str) -> None:
        try:
            for extension in ("png", "pdf"):
                path = output / f"{stem}.{extension}"
                figure.savefig(path, dpi=180, bbox_inches="tight")
                artifacts.append(path)
        finally:
            plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.8, 4.8))
    for index, probability in enumerate(probabilities):
        points = summary["learning_curve"]["conditions"][_pkey(probability)]
        valid = [point for point in points if point["mean"] is not None]
        if not valid:
            continue
        color = _COLORS[index % len(_COLORS)]
        axis.plot([point["effective_updates"] for point in valid], [point["mean"] for point in valid],
                  color=color, label=_LABELS.get(probability, "ORCA"))
        intervals = [point for point in valid if point["ci95"] is not None]
        if intervals:
            axis.fill_between([point["effective_updates"] for point in intervals],
                              [point["ci95"][0] for point in intervals],
                              [point["ci95"][1] for point in intervals], color=color, alpha=0.18)
    if prior is not None:
        axis.axhline(prior["mu_rho"], linestyle="--", color="black", label="Common prior mean")
    if not cohort["retained_seed_count"]:
        axis.text(0.5, 0.5, "No pedestrian IDs reach the checkpoint in all conditions", transform=axis.transAxes, ha="center")
    axis.set(xlabel="measurement update count n", ylabel="Mean responsiveness estimate μ")
    axis.set_xticks(range(0, int(primary) + 1, 2))
    for label in (axis.xaxis.label, axis.yaxis.label,
                  *axis.get_xticklabels(), *axis.get_yticklabels(), *axis.texts):
        label.set_fontsize(label.get_fontsize() * 1.15 * 1.5 * 0.85)
    axis.grid(alpha=0.2)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize=9.2 * 1.5 * 0.85, loc="upper right")
    figure.tight_layout()
    save(figure, "figure4_belief")

    return artifacts
