"""Pair the fast panel with its own Dense rows and the stopped reference run."""

import statistics as st

from scripts import split_ffn_budget as budget
from scripts import split_ffn_fast as fast
from scripts import split_ffn_matrix_report as audit
from scripts.split_4096_report import DOCS, read, write


def compare_runtimes(rows, previous):
    plan = budget.schedule()
    audit.verify_pairs(rows, plan)
    audit.verify_pairs(previous, plan[:21])
    for current, prior in zip(rows[:21], previous, strict=True):
        if any(current[k] != prior[k] for k in ("order", "ordinary", "ffn")):
            raise ValueError("mismatched initialization or batch order")
        yield {
            "current": current["job"],
            "prior": prior["job"],
            **{k: current[k] for k in ("width", "seed", "rule", "atoms")},
            **{
                "change_" + k: float(current[k]) - float(prior[k])
                for k in ("initial", *audit.HISTORY)
            },
            "speedup": float(prior["ms"]) / float(current["ms"]),
            **{
                "change_" + k: float(current[k]) - float(prior[k])
                for k in ("allocated_mib", "reserved_mib")
            },
        }


def summary(rows):
    audit.verify_pairs(rows, budget.schedule())
    controls = {
        (int(x["width"]), int(x["seed"])): x for x in rows if x["rule"] == "dense"
    }
    for cell in budget.summary(rows):
        d, rule = cell["width"], cell["rule"]
        group = [x for x in rows if int(x["width"]) == d and x["rule"] == rule]
        paired = [(r, controls[d, int(r["seed"])]) for r in group]
        yield {
            **cell,
            "eta": group[0]["eta"],
            "penalty": group[0]["penalty"],
            **{
                "vs_replay_" + k: st.mean(float(r[k]) - float(c[k]) for r, c in paired)
                for k in audit.FINAL
            },
            "median_ms": st.median(float(r["ms"]) for r in group),
            "median_dense_ms": st.median(float(c["ms"]) for _, c in paired),
            "median_cost": st.median(
                float(r["ms"]) / float(c["ms"]) for r, c in paired
            ),
            "median_setup_s": st.median(float(r["setup_s"]) for r in group),
            "max_allocated_mib": max(float(r["allocated_mib"]) for r in group),
            "max_reserved_mib": max(float(r["reserved_mib"]) for r in group),
        }


def main():
    rows = audit.table(fast.STUDY, "measures")
    previous = audit.table(budget.STUDY, "partial-measures")
    for label, records in (
        ("runtime", list(compare_runtimes(rows, previous))),
        ("summary", list(summary(rows))),
    ):
        path = DOCS / f"{fast.STUDY}-{label}.csv"
        if not path.exists():
            write(path, records)
        if read(path) != [{k: str(v) for k, v in r.items()} for r in records]:
            raise ValueError("incorrect stored " + label)
        print(label, len(records))


if __name__ == "__main__":
    main()
