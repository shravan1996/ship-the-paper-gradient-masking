"""Run the whole experiment and write results.json.

    python3 eval.py                 full run, one model seed
    python3 eval.py --quick         40 evaluation points instead of 120, for a fast sanity check
    python3 eval.py --seeds 5       repeat across 5 model seeds and write stability.json

What it measures, for each of four classifiers:

  clean accuracy; robust accuracy under FGSM, PGD, random search and transfer; an epsilon sweep;
  the adaptive attack aimed at that classifier's masking mechanism; and then the five diagnostic
  signs of Athalye et al. section 3, applied mechanically.

It also runs a capacity probe, because adversarial training at this epsilon needs a wide enough
network and the failure mode when it does not have one is worth seeing.

Everything is deterministic given the seeds. No network, no GPU, no third-party package.
"""

import argparse
import json
import random
import statistics
import sys
import time

from data.glyphs import CLASSES, DIM, splits
from src import attacks, diagnostics
from src.defenses import AdversariallyTrained, train_all
from src.model import Net

HIDDEN = 48
EPOCHS = 60
EPSILON = 0.20
PGD_STEPS = 30
EOT_SAMPLES = 8
RANDOM_DRAWS = 200
SWEEP = (0.05, 0.10, 0.20, 0.40, 1.00)
UNBOUNDED = 1.00
SEED = 20260812

#: Which adaptive attack targets which masking mechanism, and why that is the right pairing.
ADAPTIVE = {
    "quantized": ("bpda", "identity backward pass through the rounding step, section 4.1"),
    "randomized": ("eot", f"gradient averaged over {EOT_SAMPLES} draws of the shift, section 4.2"),
}

#: Hidden widths for the capacity probe. Madry et al. 2018 report that training against a strong
#: adversary needs capacity (their Figure 4). The smaller widths here are below what this task
#: needs, and what they do instead is worth measuring rather than assuming.
CAPACITY_WIDTHS = (12, 20, 48)

HEADLINE = ("clean", "fgsm", "pgd", "random", "transfer", "adaptive")


def _attack_fn(name, defense, rng):
    if name == "fgsm":
        return lambda x, y, _i: attacks.fgsm_perturb(defense, x, y, EPSILON, rng=rng)
    if name == "pgd":
        return lambda x, y, _i: attacks.pgd_perturb(
            defense, x, y, EPSILON, steps=PGD_STEPS, rng=rng,
        )
    if name == "bpda":
        return lambda x, y, _i: attacks.bpda_perturb(
            defense, x, y, EPSILON, steps=PGD_STEPS, rng=rng,
        )
    if name == "eot":
        return lambda x, y, _i: attacks.eot_perturb(
            defense, x, y, EPSILON, steps=PGD_STEPS, rng=rng, samples=EOT_SAMPLES,
        )
    if name == "random":
        return lambda x, y, _i: attacks.random_perturb(
            defense, x, y, EPSILON, rng=rng, draws=RANDOM_DRAWS,
        )
    raise ValueError(name)


def _sweep_of(defense, eval_x, eval_y, rng):
    return [
        (eps, attacks.robust_accuracy(
            defense, eval_x, eval_y,
            lambda x, y, _i, _e=eps: attacks.pgd_perturb(
                defense, x, y, _e, steps=PGD_STEPS, rng=rng,
            ),
            rng=rng,
        ))
        for eps in SWEEP
    ]


def measure(defense, eval_x, eval_y, transfer, verbose=True):
    """Every number one classifier contributes, plus the diagnostic verdict over them."""
    rng = random.Random(SEED)
    row = {"stochastic": defense.stochastic}

    def note(label, value):
        if verbose:
            print(f"    {label:<28} {value * 100:6.1f}%", flush=True)
        return value

    row["clean"] = note("clean accuracy", defense.score(eval_x, eval_y, rng=rng))
    for attack in ("fgsm", "pgd", "random"):
        row[attack] = note(attack, attacks.robust_accuracy(
            defense, eval_x, eval_y, _attack_fn(attack, defense, rng), rng=rng,
        ))
    row["transfer"] = note("transfer from undefended", attacks.robust_accuracy(
        defense, eval_x, eval_y, lambda _x, _y, index: transfer[index], rng=rng,
    ))

    sweep = _sweep_of(defense, eval_x, eval_y, rng)
    for eps, value in sweep:
        note(f"pgd at epsilon={eps}", value)
    row["sweep"] = [list(pair) for pair in sweep]
    # The unbounded budget is the top of the sweep, so reuse it rather than paying twice.
    row["unbounded"] = dict(sweep)[UNBOUNDED]

    if defense.name in ADAPTIVE:
        attack, why = ADAPTIVE[defense.name]
        row["adaptive_attack"] = attack
        row["adaptive_rationale"] = why
        row["adaptive"] = note(f"adaptive: {attack}", attacks.robust_accuracy(
            defense, eval_x, eval_y, _attack_fn(attack, defense, rng), rng=rng,
        ))
        row["adaptive_drop"] = row["pgd"] - row["adaptive"]

    row["diagnostics"] = diagnostics.run({**row, "sweep": sweep})
    if verbose:
        print(f"    diagnostics fired            {row['diagnostics']['fired_count']}/5"
              f"   -> {row['diagnostics']['verdict']}", flush=True)
    return row


def run_once(train, evaluate, seed, verbose=True):
    """Train all four classifiers at one seed and measure them."""
    (train_x, train_y), (eval_x, eval_y) = train, evaluate
    started = time.perf_counter()
    defenses = train_all(
        train_x, train_y, DIM, HIDDEN, CLASSES,
        seed=seed, epochs=EPOCHS, train_epsilon=EPSILON,
    )
    if verbose:
        print(f"  trained 4 classifiers in {time.perf_counter() - started:.1f}s", flush=True)

    # Transfer examples come from the undefended model, the only one every attacker can build.
    transfer = attacks.transfer_set(
        defenses["undefended"], eval_x, eval_y, EPSILON, steps=PGD_STEPS,
    )

    rows = {}
    for name, defense in defenses.items():
        if verbose:
            print(f"\n{name}", flush=True)
        rows[name] = measure(defense, eval_x, eval_y, transfer, verbose=verbose)
    return rows, transfer


def capacity_probe(train, evaluate, transfer):
    """Adversarially train the same recipe at three widths and diagnose each result.

    The point is not that a wider network is better. It is that a network too small to fit the
    robust objective does not fail loudly. It reports a robust accuracy, and that number has to be
    caught by something other than reading it.
    """
    (train_x, train_y), (eval_x, eval_y) = train, evaluate
    print("\ncapacity probe: adversarial training at three widths", flush=True)
    rows = []
    for width in CAPACITY_WIDTHS:
        defense = AdversariallyTrained(Net(DIM, width, CLASSES, seed=SEED + width))
        defense.net.fit(
            train_x, train_y, epochs=EPOCHS, seed=1,
            transform=lambda x, label, rng: attacks.pgd_perturb(
                defense, x, label, EPSILON, steps=5, rng=rng,
            ),
        )
        row = measure(defense, eval_x, eval_y, transfer, verbose=False)
        row["hidden"] = width
        #: A classifier that always answers the same thing scores this and cannot be attacked.
        row["chance"] = 1.0 / CLASSES
        rows.append(row)
        print(f"  hidden={width:<4} clean {row['clean'] * 100:5.1f}%   "
              f"pgd {row['pgd'] * 100:5.1f}%   signs {row['diagnostics']['fired_count']}/5",
              flush=True)
    return rows


def stability(train, evaluate, seeds):
    """Repeat the whole experiment across model seeds, so a small gap can be believed or dropped."""
    print(f"\nstability: repeating across {len(seeds)} model seeds", flush=True)
    per_seed = []
    for index, seed in enumerate(seeds, start=1):
        rows, _ = run_once(train, evaluate, seed, verbose=False)
        per_seed.append({name: row for name, row in rows.items()})
        print(f"  seed {index}/{len(seeds)} done", flush=True)

    summary = {}
    for name in per_seed[0]:
        fields = {}
        for field in HEADLINE + ("adaptive_drop",):
            values = [run[name][field] for run in per_seed if field in run[name]]
            if not values:
                continue
            fields[field] = {
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
                "values": values,
            }
        fired = [run[name]["diagnostics"]["fired_count"] for run in per_seed]
        fields["fired_count"] = {"min": min(fired), "max": max(fired), "values": fired}
        summary[name] = fields
    return {"seeds": seeds, "per_defense": summary}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="evaluate on 40 points instead of 120")
    parser.add_argument("--seeds", type=int, default=1, help="repeat across N model seeds")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args(argv)

    eval_count = 40 if args.quick else 120
    (train_x, train_y), (test_x, test_y) = splits()
    train = (train_x, train_y)
    evaluate = (test_x[:eval_count], test_y[:eval_count])

    print(f"training on {len(train_x)} points, evaluating {eval_count}", flush=True)
    rows, transfer = run_once(train, evaluate, seed=1)

    results = {
        "config": {
            "grid": f"{DIM} pixels", "hidden": HIDDEN, "epochs": EPOCHS, "classes": CLASSES,
            "train": len(train_x), "test": len(test_x), "evaluated": eval_count,
            "epsilon": EPSILON, "pgd_steps": PGD_STEPS, "eot_samples": EOT_SAMPLES,
            "random_draws": RANDOM_DRAWS, "sweep": list(SWEEP), "unbounded": UNBOUNDED,
            "capacity_widths": list(CAPACITY_WIDTHS), "seed": SEED,
            "python": sys.version.split()[0],
        },
        "defenses": rows,
        "capacity": capacity_probe(train, evaluate, transfer),
    }

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")

    print("\nsummary")
    print(f"  {'classifier':<13}{'clean':>8}{'fgsm':>8}{'pgd':>8}{'adaptive':>10}{'signs':>7}")
    for name, row in rows.items():
        adaptive = f"{row['adaptive'] * 100:.1f}%" if "adaptive" in row else "n/a"
        print(f"  {name:<13}{row['clean'] * 100:7.1f}%{row['fgsm'] * 100:7.1f}%"
              f"{row['pgd'] * 100:7.1f}%{adaptive:>10}"
              f"{row['diagnostics']['fired_count']:>5}/5")
    print(f"\nwrote {args.out}")

    if args.seeds > 1:
        report = stability(train, evaluate, list(range(1, args.seeds + 1)))
        with open("stability.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        print("\nstability across seeds")
        for name, fields in report["per_defense"].items():
            drop = fields.get("adaptive_drop")
            tail = (f"   adaptive drop {drop['min'] * 100:+.1f} to {drop['max'] * 100:+.1f} pts"
                    if drop else "")
            print(f"  {name:<13}pgd {fields['pgd']['min'] * 100:5.1f}% to "
                  f"{fields['pgd']['max'] * 100:5.1f}%   "
                  f"signs {fields['fired_count']['min']}-{fields['fired_count']['max']}/5{tail}")
        print("\nwrote stability.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
