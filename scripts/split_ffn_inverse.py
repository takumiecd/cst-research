"""Select integer counts from round rates before observing the matching first updates."""

import argparse
import json
from pathlib import Path

from scripts import split_ffn_matrix as fits
from scripts import split_ffn_transfer as theory
from scripts import split_ffn_transfer_report as inverse
from scripts import split_ffn_transfer_step as probe
from scripts import split_width as width

STUDY = "split-ffn-inverse-20261226"
SEEDS = (846071, 846072, 846073)
WIDTHS = (256, 512, 1024)
RATES = (0.008, 0.010, 0.016, 0.024, 0.032, 0.064)
TRAJECTORIES = RATES[:3]
MARGIN = 0.02


def predict(d, eta, tau=theory.TARGET):
    a = inverse.count_from_change(d, eta, tau)
    m = round(a / d)
    if d < 32 or d % 32 or not 1 <= m <= 4 * d:
        raise ValueError("rate implies an unsupported count or width")
    k = theory.probe.product(d, m)
    return {
        "continuous": a,
        "mult": m,
        "atoms": m * d,
        "eta": eta,
        "penalty": k / eta,
        "predicted": eta * theory.h(m),
    }


def case(d, seed, eta, step=False):
    if not eta:
        return fits.row(d, seed, "dense", 0, 0.001 * 256 / d if step else 0, 0)
    x = predict(d, eta)
    return fits.row(
        d, seed, f"eta{round(1000 * eta):03d}", x["mult"], eta, x["penalty"]
    )


def schedule():
    rows = []
    for j, s in enumerate(SEEDS):
        rows.append(case(256, s, 0))
        for eta in TRAJECTORIES[j:] + TRAJECTORIES[:j]:
            rows.append(case(256, s, eta))
    return rows


def first_plan():
    return [case(d, s, eta, True) for s in SEEDS for d in WIDTHS for eta in (0, *RATES)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.npy"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--width", type=int)
    parser.add_argument("--eta", type=float)
    parser.add_argument("--target", type=float, default=theory.TARGET)
    parser.add_argument("--cpu-check", action="store_true")
    a = parser.parse_args()
    if a.width is not None or a.eta is not None:
        if a.width is None or a.eta is None or a.out:
            parser.error("supply --width and --eta and omit --out for a count forecast")
        print(json.dumps(predict(a.width, a.eta, a.target)))
        return
    rows = first_plan()
    if not a.out:
        print(json.dumps(rows))
        return
    if a.cpu_check:
        rows = [case(256, 846031, v, True) for v in (0, 0.010, 0.016)]
    else:
        p = json.loads((width.REPO / width.REGISTRY / (STUDY + ".json")).read_text())[
            "protocol"
        ]
        if p["first_plan"] != rows or p["plan"] != schedule():
            raise ValueError("unregistered inversion")
        for path, h in p["source_hashes"].items():
            if fits.digest(width.REPO / path) != h:
                raise ValueError("changed diagnostic source")
    probe.run(rows, a.train, a.out, "cpu" if a.cpu_check else "cuda")


if __name__ == "__main__":
    main()
