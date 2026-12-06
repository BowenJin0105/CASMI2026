#!/usr/bin/env python3
"""Predict ranked neutral formulas from CASMI Parquet spectra."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import tempfile
import time

import duckdb
import numpy as np

from chemistry import (
    MASS, FormulaEnumerator, composition_prior, formula_text, fragment_evidence, make_spectrum,
    normalise_label,
)


DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data"
SPECTRUM_FIELDS = (
    "precursor_mz, adduct, ionization_mode, ms2_mzs, "
    "ms2_normalized_intensities, instrument_type"
)
PREDICTION_FIELDS = (
    "molecule_id", "rank", "formula", "score", "method", "exact_mass_da",
    "median_error_ppm", "best_abs_error_ppm", "mass_support_spectra",
    "mass_score", "fragment_score", "composition_prior", "mist_rank_score", "supporting_spectrum_ids",
)
DIAGNOSTIC_FIELDS = (
    "molecule_id", "status", "spectra", "usable_precursors", "fragment_spectra",
    "mist_spectra", "enumerated_formulas", "neutral_mass_median_da", "neutral_mass_span_ppm",
    "input_issues",
)


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number.")
    return parsed


def fraction(value):
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("Expected a number from zero to one.")
    return parsed


def read_groups(args):
    """Read test observations or sample labelled training groups by stable identity."""
    with duckdb.connect(config={"threads": 1}) as db:
        if args.split == "test":
            path = str(args.data_dir / "test.parquet")
            rows = db.execute(
                f"SELECT molecule_id, spectrum_id, {SPECTRUM_FIELDS} FROM read_parquet(?)",
                [path],
            ).fetchall()
        else:
            path = str(args.data_dir / "train.parquet")
            where = "WHERE ingest_lib = ?" if args.validation_source else ""
            limit = f"LIMIT {args.train_preview_rows}" if args.train_preview_rows else ""
            parameters = [path]
            if args.validation_source:
                parameters.append(args.validation_source)
            # Only the bounded preview needs to materialise spectra before choosing groups.
            materialisation = " AS MATERIALIZED" if args.train_preview_rows else " AS NOT MATERIALIZED"
            rows = db.execute(
                f"""
                WITH source{materialisation} (
                    SELECT inchikey14, molecular_formula, file_row_number, {SPECTRUM_FIELDS}
                    FROM read_parquet(?, file_row_number = true) {where} {limit}
                ), selected AS (
                    SELECT DISTINCT inchikey14
                    FROM source
                    WHERE inchikey14 IS NOT NULL AND inchikey14 <> ''
                    ORDER BY md5(concat(?, inchikey14)), inchikey14
                    LIMIT ?
                )
                SELECT inchikey14, molecular_formula, {SPECTRUM_FIELDS}
                FROM source JOIN selected USING (inchikey14)
                ORDER BY inchikey14, file_row_number
                """,
                [*parameters, str(args.seed), args.limit or 100],
            ).fetchall()

    groups = defaultdict(list)
    truth = defaultdict(set)
    for row in rows:
        molecule_id, trace, *observed = row
        if args.split == "validation":
            if trace:
                truth[molecule_id].add(normalise_label(trace))
            trace = f"s{len(groups[molecule_id]) + 1:03d}"
        groups[molecule_id].append((trace, *observed))

    selected_ids = sorted(groups)
    if args.split == "test" and args.limit:
        selected_ids = selected_ids[:args.limit]
    if not selected_ids:
        raise ValueError("No molecule groups matched the requested dataset or validation source.")
    return [(key, groups[key], truth[key]) for key in selected_ids]


def select_spectra(spectra, limit):
    """Prefer adduct diversity, then spectra with more usable peaks."""
    ordered = sorted(spectra, key=lambda spec: (-len(spec.mz), str(spec.spectrum_id)))
    seen = set()
    primary, remaining = [], []
    for spectrum in ordered:
        if spectrum.adduct_name in seen:
            remaining.append(spectrum)
        else:
            primary.append(spectrum)
            seen.add(spectrum.adduct_name)
    return (primary + remaining)[:limit]


def score_molecule(molecule_id, observations, args, enumerator, mist):
    issues = Counter()
    spectra = []
    for row in observations:
        spectrum, issue = make_spectrum(*row)
        if issue:
            issues[issue] += 1
        elif spectrum.neutral_mass > args.max_mass:
            issues["outside_mass_range"] += 1
        else:
            spectra.append(spectrum)
            if not len(spectrum.mz):
                issues["no_valid_fragment_peaks"] += 1

    diagnostic = {
        "molecule_id": molecule_id, "spectra": len(observations),
        "usable_precursors": len(spectra), "input_issues": json.dumps(issues, sort_keys=True),
        "fragment_spectra": 0, "mist_spectra": 0, "enumerated_formulas": 0,
        "status": "no_usable_precursor",
    }
    if not spectra:
        return [], diagnostic, None

    neutral = np.array([spec.neutral_mass for spec in spectra])
    median_mass = np.median(neutral)
    diagnostic.update(
        neutral_mass_median_da=round(float(median_mass), 8),
        neutral_mass_span_ppm=round(float(np.ptp(neutral) / median_mass * 1e6), 4),
        status="no_formula_in_window",
    )

    # Each observation contributes its own window, including discordant masses.
    candidates = np.unique(np.vstack([
        enumerator.enumerate(mass, mass * args.mass_ppm * 1e-6, parent=True)
        for mass in np.unique(neutral)
    ]), axis=0)
    diagnostic["enumerated_formulas"] = len(candidates)
    if not len(candidates):
        return [], diagnostic, None

    masses = candidates @ MASS
    errors = 1e6 * (masses[:, None] - neutral) / neutral
    supports = np.abs(errors) <= args.mass_ppm + 1e-8
    mass_score = np.exp(-0.5 * (errors / (args.mass_ppm / 2)) ** 2).mean(axis=1)
    fragment_score = np.zeros(len(candidates))
    fragment_index = FormulaEnumerator(candidates.max(axis=0), args.max_rare_atoms)
    selected = select_spectra([spec for spec in spectra if len(spec.mz)], args.spectra_per_molecule)
    for spectrum in selected:
        column = next(i for i, item in enumerate(spectra) if item is spectrum)
        eligible = np.flatnonzero(supports[:, column])
        if len(eligible):
            scores, usable = fragment_evidence(
                spectrum, candidates[eligible], fragment_index, args.peak_limit, args.fragment_ppm,
            )
            fragment_score[eligible] += scores
            diagnostic["fragment_spectra"] += int(usable)

    if diagnostic["fragment_spectra"]:
        fragment_score /= diagnostic["fragment_spectra"]
        score = args.fragment_weight * fragment_score + (1 - args.fragment_weight) * mass_score
    else:
        score = mass_score.copy()

    prior = composition_prior(candidates)
    score = (1 - args.prior_weight) * score + args.prior_weight * prior

    mist_score = np.zeros(len(candidates))
    if mist:
        positive = select_spectra(
            [spec for spec in spectra if len(spec.mz) and mist.supports(spec)],
            args.spectra_per_molecule,
        )
        for spectrum in positive:
            column = next(i for i, item in enumerate(spectra) if item is spectrum)
            eligible = np.flatnonzero(supports[:, column])
            shortlist = sorted(
                eligible, key=lambda i: (-score[i], abs(errors[i, column]), int(i))
            )[:args.mist_shortlist]
            ranking = mist.rank(spectrum, candidates, shortlist)
            if ranking:
                diagnostic["mist_spectra"] += 1
                for rank, index in enumerate(ranking, 1):
                    mist_score[index] += 1 / np.sqrt(rank)
        if diagnostic["mist_spectra"]:
            mist_score /= diagnostic["mist_spectra"]
            score = (1 - args.mist_weight) * score + args.mist_weight * mist_score

    method = "mass_only"
    if diagnostic["fragment_spectra"]:
        method = "mass_fragment"
    if diagnostic["mist_spectra"]:
        method += "+mist_cf"
    diagnostic["status"] = "ok"

    names = [formula_text(row) for row in candidates]
    best_errors = np.min(np.abs(errors), axis=1)
    order = sorted(range(len(names)), key=lambda i: (-score[i], best_errors[i], names[i]))
    mass_order = sorted(range(len(names)), key=lambda i: (-mass_score[i], best_errors[i], names[i]))
    predictions = []
    for rank, index in enumerate(order[:args.top_k], 1):
        predictions.append({
            "molecule_id": molecule_id, "rank": rank, "formula": names[index],
            "score": round(float(score[index]), 8), "method": method,
            "exact_mass_da": round(float(masses[index]), 8),
            "median_error_ppm": round(float(np.median(errors[index])), 4),
            "best_abs_error_ppm": round(float(best_errors[index]), 4),
            "mass_support_spectra": int(supports[index].sum()),
            "mass_score": round(float(mass_score[index]), 8),
            "fragment_score": round(float(fragment_score[index]), 8),
            "composition_prior": round(float(prior[index]), 8),
            "mist_rank_score": round(float(mist_score[index]), 8) if diagnostic["mist_spectra"] else "",
            "supporting_spectrum_ids": json.dumps([
                spec.spectrum_id for spec, supported in zip(spectra, supports[index]) if supported
            ]),
        })
    return predictions, diagnostic, (names, mass_order)


def write_tsv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    started = time.monotonic()
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {args.output_dir}")
    groups = read_groups(args)
    enumerator = FormulaEnumerator(max_rare_atoms=args.max_rare_atoms)
    mist = None
    if args.backend == "mist-cf":
        from mist import MistScorer
        mist = MistScorer(args.mist_assets, args.device)

    predictions, diagnostics = [], []
    hits = Counter()
    status = Counter()
    input_issues = Counter()
    evaluated = 0
    top_ks = [k for k in (1, 3, 5, 10, 25) if k <= args.top_k]
    for index, (molecule_id, observations, labels) in enumerate(groups, 1):
        found, diagnostic, mass_result = score_molecule(molecule_id, observations, args, enumerator, mist)
        predictions.extend(found)
        status[diagnostic["status"]] += 1
        input_issues.update(json.loads(diagnostic["input_issues"]))
        if args.split == "validation":
            truth = next(iter(labels)) if len(labels) == 1 else ""
            diagnostic["true_formula"] = truth
            if truth:
                evaluated += 1
                names, mass_order = mass_result or ([], [])
                hits["enumeration"] += truth in names
                for k in top_ks:
                    hits[f"top_{k}"] += any(row["formula"] == truth for row in found[:k])
                    hits[f"mass_only_top_{k}"] += any(names[i] == truth for i in mass_order[:k])
                diagnostic["true_formula_enumerated"] = truth in names
                diagnostic["true_formula_rank"] = next(
                    (row["rank"] for row in found if row["formula"] == truth), ""
                )
        diagnostics.append(diagnostic)
        if index % 50 == 0:
            print(f"Processed {index}/{len(groups)} molecules", flush=True)

    report = {
        "split": args.split, "backend": args.backend, "molecules": len(groups),
        "molecules_with_predictions": status["ok"], "status_counts": dict(status),
        "input_issue_counts": dict(input_issues), "ranked_rows": len(predictions),
        "molecules_scored_by_mist": sum(bool(row["mist_spectra"]) for row in diagnostics),
        "settings": {
            "top_k": args.top_k, "mass_ppm": args.mass_ppm, "fragment_ppm": args.fragment_ppm,
            "max_rare_atoms": args.max_rare_atoms, "peak_limit": args.peak_limit,
            "spectra_per_molecule": args.spectra_per_molecule, "max_mass": args.max_mass,
            "fragment_weight": args.fragment_weight, "prior_weight": args.prior_weight,
        },
        "seconds": round(time.monotonic() - started, 3),
    }
    diagnostic_fields = DIAGNOSTIC_FIELDS
    if args.split == "validation":
        diagnostic_fields += ("true_formula", "true_formula_enumerated", "true_formula_rank")
        report.update(
            evaluated_molecules=evaluated, absent_or_ambiguous_labels=len(groups) - evaluated,
            validation_source=args.validation_source, seed=args.seed,
            train_preview_rows=args.train_preview_rows,
        )
        metrics = ["enumeration", *[f"top_{k}" for k in top_ks], *[f"mass_only_top_{k}" for k in top_ks]]
        report["validation_recall"] = {
            name: hits[name] / evaluated if evaluated else None for name in metrics
        }
    if mist:
        report["mist_checkpoint_sha256"] = mist.checkpoint_sha256
        report["settings"].update(
            mist_shortlist=args.mist_shortlist, mist_weight=args.mist_weight, device=args.device,
        )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".formula-run-", dir=args.output_dir.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        write_tsv(stage / "ranked_formulas.tsv", PREDICTION_FIELDS, predictions)
        write_tsv(stage / "molecules.tsv", diagnostic_fields, diagnostics)
        (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output_dir)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--backend", choices=("physical", "mist-cf"), default="physical")
    parser.add_argument("--limit", type=positive_int, help="Maximum molecule count. Validation defaults to 100.")
    parser.add_argument("--top-k", type=positive_int, default=5)
    parser.add_argument("--mass-ppm", type=positive_float, default=10)
    parser.add_argument("--fragment-ppm", type=positive_float, default=12)
    parser.add_argument("--fragment-weight", type=fraction, default=0.7)
    parser.add_argument("--prior-weight", type=fraction, default=0.25)
    parser.add_argument("--max-mass", type=positive_float, default=1500)
    parser.add_argument("--max-rare-atoms", type=int, choices=range(7), default=3)
    parser.add_argument("--peak-limit", type=positive_int, default=16)
    parser.add_argument("--spectra-per-molecule", type=positive_int, default=3)
    parser.add_argument("--validation-source", help="Only sample spectra from this training library.")
    parser.add_argument("--train-preview-rows", type=positive_int, help="Bound training reads for a smoke test.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mist-assets", type=Path, default=Path(__file__).resolve().parent / "assets" / "mist-cf")
    parser.add_argument("--mist-shortlist", type=positive_int, default=32)
    parser.add_argument("--mist-weight", type=fraction, default=0.35)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.split == "test" and (args.validation_source or args.train_preview_rows):
        parser.error("Training selectors require --split validation.")
    run(args)


if __name__ == "__main__":
    main()
