# CASMI 2026 — Pretrained De Novo Molecular Structure Prediction

**Implementation brief for Codex CLI**  
**Date:** 2026-12-06  
**Status:** Proposed architecture and execution plan; not an implemented or benchmarked solution.

## 0. Instructions to the coding agent

Act as a research software engineer working on Enveda CASMI 2026 — Molecule ID From Mass Spectra. Inspect the current repository before making changes; reuse its data loaders, environment conventions, evaluation code, and existing inference artifacts where appropriate. Do not overwrite or break the current retrieval baseline. Implement the work incrementally, starting with a minimal pretrained de novo inference pipeline. Do not train a new foundation model or download all assets at once. Prefer working, tested code over speculative architecture changes.

The user wants to investigate **genuine de novo molecular structure prediction**, not merely retrieval from PubChem, COCONUT, or another structure database. A generated molecule need not already exist in a candidate library. It is still appropriate to generate multiple structures, validate them, and rank them: this is generation followed by ranking, rather than database retrieval.

First produce a short repository audit and a concrete implementation task list. Then execute Phase 0 and the smallest feasible smoke test in Phase 1. Record blockers and actual observations; never report an unrun experiment as successful. Ask for clarification only for a material unresolved permission, data access, or resource issue. Do not submit to Kaggle automatically.

## 1. Competition objective and constraints

- Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- Input: tandem mass spectra (MS/MS) and experimental metadata; multiple spectra can belong to the same unknown molecule.
- Output: up to 25 ranked SMILES for each `molecule_id`, formatted exactly as the official sample submission requires.
- Goal: recover the correct molecular **connectivity** (not merely molecular formula, and not a 3D conformer).
- Metric: MRR@25. A correct structure at rank r ≤ 25 contributes 1/r; missing or below rank 25 contributes zero. Average over molecules, not spectra.
- Use the official evaluation implementation to verify canonicalization, stereochemistry/tautomer handling, invalid-SMILES behavior, duplicate handling and submission layout. Do not substitute raw SMILES equality or assume that raw InChIKey14 alone exactly reproduces the metric.
- Public/free external data and pretrained models are allowed in principle, but verify the exact current rules, model-weight licenses, provenance, restrictions on training data and winning-solution obligations. Public code alone does not establish that a checkpoint is eligible. In particular, investigate proprietary NIST-derived assets rather than assuming they are allowed.
- The anticipated submission environment is an offline Kaggle notebook with a 9-hour runtime cap; confirm the current rules and hardware limits before packaging. Download and prepare permitted assets outside the offline inference job. No inference-time web calls.

Official references:
- https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data
- https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules
- https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation
- https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank (verify against current official evaluation page)

## 2. Target architecture

### 2.1 First milestone: generation-only pipeline

```mermaid
flowchart TD
    A[CASMI spectra and metadata] --> B[Dataset adapter and molecule grouping]
    B --> C[Neutral mass and formula hypothesis inference]
    B --> D[Model-specific spectrum preprocessing]
    C --> E[FRIGID-base: MIST plus diffusion decoder]
    D --> E
    C --> F[MS-GPT: MIST plus conditional language model]
    D --> F
    C --> G[MS2Forge: spectrum-conditioned generation]
    D --> G
    C --> H[DiffMS: graph diffusion, optional]
    D --> H
    E --> I[Generated structures only]
    F --> I
    G --> I
    H --> I
    I --> J[RDKit validity, formula and mass checks, deduplication]
    J --> K[Generation confidence and optional spectral scoring]
    B --> K
    K --> L[Top 25 SMILES per molecule]
    L --> M[Official MRR at 25 and submission validation]
```

Implement only one generation branch first. FRIGID-base is the initial engineering baseline, not a claim that it is currently the most accurate model on CASMI. No retrieval pool is required in this milestone. Formula enumeration is allowed: enumerating elemental compositions is not the same as retrieving complete molecular structures.

### 2.2 Second milestone: optional hybrid with the existing IONWRAITH baseline

```mermaid
flowchart TD
    A[CASMI spectra and metadata] --> B[Existing IONWRAITH retrieval pipeline]
    A --> C[Independent de novo pipeline]
    B --> D[Existing ranked structures]
    C --> E[Generated structures]
    D --> F[Canonical candidate union, provenance preserved]
    E --> F
    F --> G[Shared scoring and calibrated re-ranking]
    A --> G
    G --> H[Top 25 SMILES]
```

Reference notebook: https://www.kaggle.com/code/lucifer19/ionwraith-v11-evidence-guided-molecule-id

The earlier discussion described the downloaded notebook as a later v22 iteration with multiple retrieval engines, FPNet, LightGBM, forward spectrum prediction, neural scorers, and subsequent evidence-based re-ranking. Treat that description as context, not as a verified API. Inspect the actual local notebook/version and adapters before integration. Preserve its baseline outputs for comparison. Do not pass FPNet logits into a different generator without matching fingerprint definition, ordering, dimensionality, and training distribution.

## 3. Public model shortlist and implementation order

| Priority | Model | Role / expected input | Output | Public source |
|---|---|---|---|---|
| Required | MIST-CF | Spectrum and precursor information → formula hypotheses | Ranked elemental formulas | https://github.com/samgoldman97/mist-cf |
| 1 | FRIGID-base | Spectrum + formula; native MIST fingerprint encoder and masked diffusion decoder | SAFE strings convertible to SMILES | https://github.com/coleygroup/FRIGID |
| 2a | MS2Forge | Spectrum-conditioned Bayesian flow generation; check exact formula and metadata requirements in repository | Generated molecules | https://github.com/huaqiyao/MS2forge |
| 2b | MS-GPT | Spectrum + formula → MIST posterior → conditional molecular language model | SAFE strings convertible to SMILES | https://github.com/VIKI623/MS-GPT |
| 3 | DiffMS | Spectrum + formula; MIST encoder and discrete graph diffusion | Molecular graphs convertible to SMILES | https://github.com/coleygroup/DiffMS |
| Optional | ICEBERG / GLACIER | Molecular structure and supported experimental conditions → simulated spectrum | Forward spectrum evidence | https://github.com/coleygroup/ms-pred |

The priority is an implementation hypothesis, not a leaderboard ranking. After FRIGID, choose between MS2Forge and MS-GPT according to compliance, runnable checkpoints, domain coverage, and runtime. Do not assume that published known-formula benchmark accuracy transfers to CASMI, that the newest model is necessarily best, or that all published versions support negative-ion spectra.

### 3.1 FRIGID: initial baseline

- Paper: https://proceedings.mlr.press/v306/bohde26a.html ; https://arxiv.org/abs/2604.16648
- The repository describes a spectrum-conditioned masked diffusion model that generates SAFE strings using a MIST-predicted Morgan fingerprint and molecular formula. Its optional ICEBERG refinement can modify parts of generated structures based on forward-spectrum evidence.
- The public repository advertises decoder, MIST and ICEBERG checkpoints. Use the repository's current official checkpoint links, check release notes and pin the compatible encoder/decoder versions. Check provenance separately for each component, including the optional forward model.
- Relevant upstream scripts observed in the README: `scripts/benchmark_spec2mol.py` and `scripts/spec2mol_scaling.py`. Inspect current `--help`, source and config; do not assume these benchmark scripts accept arbitrary CASMI parquet files without adaptation.
- Start with FRIGID-base and its native MIST encoder, no iterative refinement. Reproduce a small upstream example. Adapt inputs, then add predicted formulas. Only after profiling consider 1–2 refinement rounds on low-confidence molecules.
- Preserve both native generation scores and fingerprint matching scores, if available. Decode SAFE with the upstream library, validate the resulting structures with RDKit.

### 3.2 MS-GPT: complementary generative branch

- Paper: https://arxiv.org/abs/2607.23607
- Model weights: https://huggingface.co/nielsr/MS-GPT-MLM ; follow repository asset instructions for the compatible MIST, SAFE-GPT backbone, LoRA adapter and calibration assets.
- The README describes a known-formula generation task using a spectrum-derived fingerprint posterior, multiple thresholded queries and generation-frequency consensus. The full pipeline needs more than the standalone language-model checkpoint.
- Verify benchmark-specific calibration and adapter compatibility. Treat calibration for CASMI as a validation task; do not calibrate on test labels. Start with the native model stack. The upstream default uses 100 generation samples; benchmark smaller budgets on CASMI before scaling.

### 3.3 MS2Forge: complementary generation and fragment-informed scoring

- Paper link to verify: https://doi.org/10.1021/jacsau.6c01423
- Public repository advertises pretrained MassSpecGym assets. Inspect the actual `ms2mol.pt` inference checkpoint, model configuration, format converter, dependencies and whether additional checkpoints are mandatory. The advertised `graph2mol.pt` is described as a teacher checkpoint; do not assume it is required during inference.
- Confirm what its reported CASMI benchmark refers to. Do not treat it as a verified Enveda CASMI 2026 leaderboard result.
- Use its native inference and candidate scores first. Determine how formula hypotheses and negative-ion spectra are handled from the source rather than assuming compatibility.

### 3.4 DiffMS: optional graph generation comparator

- Paper: https://proceedings.mlr.press/v267/bohde25a.html
- Repository advertises end-to-end and encoder/decoder checkpoints. Run the finetuned inference checkpoint rather than retraining from scratch. Check PyTorch, PyG and CUDA compatibility in its own environment.
- Use predicted elemental composition to constrain graph generation; convert valid graphs to SMILES. Profile memory and runtime carefully before including it in the offline submission.

### 3.5 Additional Codex-oriented reference (optional)

The Coley group advertises an agent-oriented MS/MS structure elucidation project: https://github.com/coleygroup/msms-structure-elucidation.skills . Inspect it if available for examples of model invocation and format conversion. Its full repository was not accessible during this brief's research, so it is not a required dependency. Review installation scripts, tool behavior and network dependencies before executing them; avoid retrieval services in the pure-generation branch and offline competition run.

## 4. Phase 0 — Audit, assets, environment, and data contract

### 4.1 Repository and resource audit

- Identify the existing CASMI repository root, dataset locations, code organization, environment manager, available GPU(s), CUDA driver/runtime and scratch capacity. Do not assume local paths from earlier conversations. If using HPC, execute compute-heavy jobs on allocated compute nodes, not login nodes.
- Read the actual `train.parquet`, `test.parquet`, and sample submission schema. Log shapes, dtypes, missing values, spectrum counts per molecule, ion modes, adducts, precursor ranges, and instruments. Do not assume a particular number of hidden test molecules or spectra.
- Inspect each candidate upstream repository at a pinned commit. Record license, model release URLs, exact file names, size, hashes, model/data provenance, supported adducts/modes, formula inputs, and inference API. Separate verified facts from unknowns. Use isolated environments if dependencies conflict. Check that weights come from trusted official releases; prefer safer serialization where available and do not load arbitrary untrusted pickle-based checkpoints.
- Maintain `assets_manifest.json` (or CSV) with `model`, `component`, `repo_url`, `commit`, `checkpoint_url`, `sha256`, `license_code`, `license_weights`, `training_data`, `allowed_modes`, `status`, `local_path`, `notes`. Use status values `unverified`, `verified_public`, `eligible`, `blocked`, `smoke_tested`. Do not label an asset eligible until the rules/provenance review is complete.

### 4.2 Internal input representation

Map actual column names to a stable representation. Expected competition columns include `ms2_mzs`, `ms2_normalized_intensities`, `precursor_mz`, `adduct`, `ionization_mode`, `collision_energy_ev`, `instrument_type`; test also has `molecule_id` and `spectrum_id`. Confirm names and types. Training may instead require grouping by normalized structure identity (`inchikey14` or official canonical key). Keep labels strictly separate from test inference.

```python
# Proposed internal contract; implement after inspecting parquet types.
@dataclass
class SpectrumRecord:
    molecule_id: str
    spectrum_id: str
    mz: np.ndarray                 # sorted, finite positive m/z
    intensity: np.ndarray          # aligned, finite nonnegative intensity
    precursor_mz: float
    adduct: str | None
    ion_mode: str | None
    collision_energy_ev: list[float] | None
    instrument_type: str | None
```

Do not apply one universal binning or intensity transform to all models. Keep raw competition arrays and build a per-model adapter using the exact training-time preprocessing. Handle precursor peaks, neutral losses, collision-energy lists, missing metadata, unsupported adducts and positive/negative mode according to upstream requirements. Never silently relabel negative-ion data as positive-ion data. If one checkpoint cannot process a mode, record unsupported coverage and try an eligible alternative.

### 4.3 Formula hypotheses (critical dependency)

The competition test input provides measured precursor m/z and adduct, not the true neutral molecular formula.

1. Convert observed precursor m/z to neutral monoisotopic mass using a tested adduct table; handle charge and multimers explicitly. For an ion of the form `[nM + delta]^z`, use `M = (abs(z) * mz - delta_mass) / n` with a consistent electron/proton mass convention. Cross-check positive/negative examples and isotope issues.
2. Estimate mass from the same molecule's compatible spectra; preserve conflicting adduct/mass observations and do not force an invalid consensus. Calibrate tolerances on labeled validation data only.
3. Use MIST-CF for supported inputs; inspect available checkpoints and data licenses, including any SIRIUS dependency. If it cannot handle a mode/adduct or the eligible assets are unavailable, enumerate formulas within a configurable mass window using chemically sensible element bounds, valence/DBE checks and available fragment evidence. Validate element coverage and formula consistency; do not confuse this fallback with full molecule retrieval.
4. Generate ranked top-K hypotheses with confidence, formula, mass error, method and supporting spectra. Initial experiments: K=1, 3, 5 and mass windows 5/10/20 ppm as validation hypotheses, not established defaults. Avoid exploding the search space; ensure uncommon but plausible elements are not silently excluded.
5. Compare predicted-formula top-K recall with oracle-formula generation on validation. True formula is allowed only in a diagnostic oracle experiment, never as a feature in end-to-end validation or test inference.

## 5. Validation protocol (before scoring the public leaderboard)

Construct reproducible molecule-level validation from competition training data with fixed seeds. Group all spectra of a connectivity identity together. Make splits before building spectral reference sets, training any calibration/ranker, or selecting thresholds. Use identity-disjoint partitions and a harder scaffold/structure-disjoint or similarity-binned holdout. Preserve a representative instrument/mode and natural-product subset when feasible. Report sample sizes and unsupported coverage.

Suggested validation slices:
- Smoke: 10–20 eligible molecules spanning common adducts, spectrum lengths and modes; include invalid/unsupported examples for error handling.
- Development: ~100–300 distinct molecules (resource-dependent).
- Final: ~1,000 or more distinct molecules if feasible, fixed and untouched by tuning; report uncertainty using molecule-level bootstrap.
- Hybrid novelty slice: molecules missing from the retrieval pool, measured using the actual frozen baseline candidate list. Distinguish this from absence in an entire database or global chemical novelty.

Audit overlap between checkpoint training corpora and competition validation structures if upstream manifests are available. External pretrained models may have encountered validation structures in their structure-only or spectrum training data. A local split does not make pretrained weights fold-safe. Report overlap/unknown provenance, and when possible stratify by training-corpus membership. Do not claim true novel-molecule generalization merely because a molecule is absent from a retrieved candidate list.

Use the same validation folds for all models. Separate two tasks:
- **Oracle formula diagnostic:** supply known formula to measure generation capability independent of formula inference.
- **End-to-end:** infer formula from observed spectrum/metadata. This is the only relevant estimate for an actual submission.

Metrics:
- Formula top-1/top-3/top-5 recall and formula hypothesis coverage.
- Raw generation validity, formula consistency, unique structures, candidates per molecule, coverage/failure rate.
- Candidate recall@K before ranking (K=25, 50, 100, or full pool) and exact-match top-1/top-5/top-25, official MRR@25 after ranking.
- Candidate novelty relative to a versioned reference set and overlap with baseline candidates. Report the fraction of correct molecules recovered exclusively by generation.
- Runtime per spectrum/molecule, GPU peak memory, overall projection with safety margin.
- Count all evaluation molecules including failures; provide conditional metrics only alongside unconditional ones.

Do not compare published oracle-formula numbers to CASMI end-to-end numbers as though the settings were identical. Do not tune based on repeated public leaderboard feedback.

## 6. Phase 1 — FRIGID generation-only MVP

1. Acquire only verified, necessary assets for FRIGID-base + compatible MIST encoder and dependencies; initialize the formula module separately. Run an upstream sample first.
2. Implement a small adapter from CASMI records and a formula hypothesis to the model's documented input format. For the first diagnostic smoke test use a known validation formula, then switch to predicted formulas for end-to-end inference.
3. Group by molecule but initially process spectra separately. Start with one suitable spectrum per molecule as a compute baseline; choose using deterministic, validation-tested rules (e.g. supported mode, usable peak count, quality) rather than true labels. Compare 1 vs 2–3 spectra and/or a model-supported merge later. Do not naively merge different adducts, collision energies or polarities.
4. Sample generated structures with a fixed seed. Start with 16 or 32 samples per formula/spectrum as a trial budget; expand to 64/100 only if profiling and validation justify it. These are project choices, not upstream hyperparameter claims.
5. Save raw outputs (including rejected candidates with reason) and validated candidate tables. Support resumable runs and cache per `model+checkpoint+preprocessing_version+spectrum_id+formula+seed+generation_config`.
6. Use the model's native score/frequency and validation-calibrated formula confidence as a basic ranker. Deduplicate molecular connectivity before the top-25 truncation. Produce a schema-correct validation submission. Evaluate with official metric.
7. Compare oracle formula vs predicted formula and generation budgets. If MIST-CF is blocked, try eligible formula enumeration fallback rather than pretending true formulas are available at test time.

**MVP acceptance:** at least one official pretrained model demonstrably loads and generates valid candidate SMILES from CASMI-format spectra; output and metric pass unit tests; formula diagnostic and end-to-end results are reported separately; failures and actual runtime are measured. No arbitrary accuracy threshold is promised.

## 7. Phase 2 — Add complementary pretrained models

Implement each model behind the same generator interface. Do not rewrite model internals unnecessarily. Use subprocess wrappers or separate environments when GPU/package stacks conflict.

```python
class Generator(Protocol):
    def generate(self, spectrum: SpectrumRecord, formula: FormulaHypothesis,
                 budget: int, seed: int) -> list[GeneratedCandidate]: ...
```

`FormulaHypothesis` and `GeneratedCandidate` are project-level types to define, not upstream APIs. Suggested candidate table fields:

```
molecule_id, spectrum_id, formula, formula_rank, formula_score,
model_name, checkpoint_sha256, seed, sample_index, raw_representation,
raw_smiles, canonical_smiles, official_identity_key, exact_mass,
mass_error_ppm, is_valid, rejection_reason, generation_score,
generation_count, generation_rank, provenance, run_id
```

Optional scoring table includes `fp_score`, `forward_spectrum_score`, `neural_match_score`, `final_rank` and per-spectrum evidence. Store raw and standardized molecules; do not alter charge/salt/tautomer identity silently. Use the official metric-equivalent identity for deduplication, but retain representative SMILES and original provenance.

- Compare MS2Forge and MS-GPT individually against FRIGID using identical validation molecules and comparable compute budgets.
- Merge generated pools by official identity, retaining all origins and per-model/spectrum ranks. Generation counts across models or unequal sampling budgets are not directly comparable; normalize or use validated rank fusion.
- Add DiffMS only if its incremental candidate recall merits GPU time.
- Test the native FRIGID optional ICEBERG-guided refinement only after a working base generator; compare equal-wall-clock or equal-sample budgets where practical.

## 8. Phase 3 — Candidate scoring and multi-spectrum aggregation

Ranking is still necessary even though candidates are generated rather than retrieved. Use progressively more expensive evidence:

1. Hard checks: valid RDKit graph, exact formula and precursor-mass agreement where reliable, supported adduct/mode, connectivity deduplication. Log rejects; evaluate whether hard formula/mass filtering loses true candidates.
2. Native model score, generation frequency, formula probability, and predicted fingerprint consistency. Prefer native fingerprints; never compare incompatible fingerprint families or bit ordering.
3. Combine evidence across a molecule's spectra using a simple mean/max or rank fusion first; compare quality-weighted aggregation on validation. Do not sum duplicate samples blindly or let spectra-rich molecules dominate training/metrics.
4. Optional ICEBERG/GLACIER forward scoring: predict spectra for the candidate structure under supported experimental conditions and compare with observed spectra. Cache structure-condition predictions. Confirm adduct/ion-mode compatibility, normalize scores within molecule where appropriate, and avoid scoring an unsupported negative-ion spectrum with a positive-only model. Re-rank only a tractable shortlist initially.
5. Optional existing IONWRAITH neural scorer/FPNet: reuse compatible eligible checkpoints for candidate verification, not as the source of the generated molecular graph. Fit any new LightGBM/LTR model only on held-out/out-of-fold evidence from development data. Simpler rank fusion is the baseline; avoid overfitting the small validation set.

**Key experiments:** native ranking vs formula-aware ranking vs multi-spectrum ranking vs forward-scored ranking. Measure both oracle pool recall and actual MRR@25 to determine whether errors are retrieval/generation coverage or ranking errors.

## 9. Phase 4 — Optional hybrid integration with IONWRAITH

Only start once a stand-alone generated-candidate pipeline is functional. Reuse the existing retrieval result as a frozen baseline. Read its actual file formats and official identities. Record baseline candidate recall/MRR and hash the predictions used for comparison.

- Merge generated candidates with the frozen retrieval pool without deleting existing high-confidence candidates by default.
- Compare conservative insertion (e.g. one generated candidate in positions 3–25, tuned on validation) against full calibrated fusion. This is a proposed experimental guardrail, not the original notebook's exact logic.
- Try a confidence gate to run costly generation only on low-confidence retrieval queries. Define the gate on validation features (e.g. weak library evidence, low candidate margin, cross-model disagreement), never on hidden labels.
- Evaluate whether generated structures recover true answers missing from the baseline. Evaluate rank-1 losses as well as incremental recall. Preserve independent submission outputs for retrieval-only, generation-only, and hybrid.
- If no robust end-to-end improvement, retain the original retrieval submission and document generation as a research branch. Do not use leaderboard probing or hidden test feedback to infer labels.

## 10. Suggested project layout and CLI

Adapt to existing repo rather than imposing a conflicting layout. New paths are proposals; do not claim they already exist.

```text
configs/
  generation.yaml
src/casmi_gen/
  data.py               # parquet adapters and molecule grouping
  chemistry.py          # adduct mass, formula, official canonicalization
  formula.py            # MIST-CF wrapper and formula fallback
  models/
    base.py
    frigid.py
    msgpt.py
    ms2forge.py
    diffms.py
  candidates.py         # validation, deduplication, provenance
  scoring.py            # native scores, fusion, optional forward models
  evaluate.py           # official metric wrapper and diagnostics
  submission.py         # exact sample submission formatting
  cli.py                # orchestration
scripts/
  audit_assets.py
  prepare_offline_assets.py
  run_generation.py
  run_kaggle_inference.py
  # optional HPC batch scripts, based on the actual scheduler
third_party/            # pinned upstream repos (excluded from own source edits)
assets/                 # checkpoints; do not commit large files
runs/                   # config snapshots, candidates, logs, timings, metrics
tests/
  test_adduct_mass.py
  test_formula.py
  test_identity.py
  test_grouping.py
  test_submission.py
  test_metric.py
docs/
  CASMI2026_pretrained_generation_plan.md
  ASSETS.md
  EXPERIMENTS.md
```

Proposed CLI (implement only after checking existing repo conventions):

```bash
python -m casmi_gen.cli audit --config configs/generation.yaml
python -m casmi_gen.cli prepare --config configs/generation.yaml
python -m casmi_gen.cli infer --config configs/generation.yaml --split dev --model frigid --limit 20 --formula-mode oracle
python -m casmi_gen.cli infer --config configs/generation.yaml --split dev --model frigid --limit 20 --formula-mode predicted
python -m casmi_gen.cli evaluate --run-dir runs/<run_id>
python -m casmi_gen.cli submit-file --run-dir runs/<run_id> --output submission.csv
```

The above CLI is a desired local interface, not verified upstream commands. `submit-file` only writes a CSV; it does not submit externally. Make config/CLI override precedence explicit. Document commands that actually work in the repository after implementation.

Initial config proposal:

```yaml
seed: 42
models: [frigid]
formula:
  method: mist_cf_with_enumeration_fallback
  top_k: 3
  mass_tolerance_ppm: 10
  # experiment settings, validate before final submission
inference:
  max_spectra_per_molecule: 1
  samples_per_formula: 32
  refinement_rounds: 0
  resume: true
ranking:
  max_output_candidates: 25
  forward_scoring: false
  hybrid: false
```

## 11. Phase 5 — Offline deployment and reproducibility

- Package only reviewed/eligible code, weights, tokenizers, calibration files, permitted resources and platform-compatible wheel dependencies as appropriate offline Kaggle inputs. Do not package proprietary or uncertain assets or assume redistribution rights.
- Run a clean-process inference smoke test with internet disabled; ensure local paths are configurable and no hidden network/API calls or remote retrieval are required.
- Profile time and GPU memory by model, formula and spectrum. If the 9-hour cap is confirmed, target a conservative 7–7.5 hour internal budget including loading, scoring and writing. Use sequential GPU model loading, batching, caching, fixed sampling caps, timeout/failure isolation and checkpoints. Record the actual hardware; extrapolate from measured CASMI workloads, not the published GPU benchmark timings.
- Gracefully handle unsupported modes and failed generation. A pure-generation benchmark should count failures as misses. For a submission, follow official rules for fewer than 25 or empty predictions; do not fabricate molecules, repeat candidates or pad blindly. A separately evaluated hybrid fallback can provide legitimate retrieval candidates where enabled.
- Validate output against the actual sample submission: required columns/order, IDs, one row per required entity, max-25, correct ranking and delimiter, no invalid structures, metric-compatible deduplication. Save a local `submission.csv` and run report. The user decides whether to submit.
- Capture git commit, package lock/environment, GPU type, checkpoint hashes, input checksums, configs, seeds, metrics, failure counts, and elapsed times for every run.

## 12. Work plan, decision gates, and deliverables

| Phase | Deliverable | Decision gate |
|---|---|---|
| 0 | Repository audit, verified asset manifest, data schema, official metric tests, fixed validation split | Eligible runnable checkpoint and local data available |
| 1 | FRIGID-base MVP with oracle and predicted formula tests, saved candidate parquet, metrics and runtime | End-to-end candidate generation works; diagnose formula vs generation bottleneck |
| 2 | At least one complementary pretrained branch (MS2Forge or MS-GPT), optional DiffMS | Additional correct candidate coverage justifies resource use |
| 3 | Validated multi-spectrum and scoring variants | Better end-to-end MRR@25 on held-out data, or document negative result |
| 4 | Optional frozen retrieval + generation fusion | Robust incremental improvement and acceptable rank-1 losses |
| 5 | Offline reproducible Kaggle notebook/runner, submission CSV, manifest and run report | Compliance, format, memory, runtime and smoke tests pass |

Record progress in `docs/EXPERIMENTS.md` with one row per experiment: run ID, model/weight, split, formula mode, spectrum budget, samples, validity, recall@25, full-pool recall, MRR@25, Top1, time, memory, notes. Mark failures explicitly. The first concrete deliverable should be the Phase 0 audit followed by a tiny FRIGID smoke test, not a full multi-model system.

## 13. Known uncertainties and research boundaries

- Model repositories and public checkpoint availability were checked at the documentation/search-result level on 2026-12-06; no weights were downloaded or executed for this brief. The MS2Forge full README and official Kaggle rules/evaluation pages were not fully accessible in the research session; verify exact current instructions directly before implementation. Model/data eligibility is not established.
- Some checkpoints were designed for NPLIB1 or MassSpecGym; transfer to timsTOF and other competition spectra, negative ion support, formula coverage, and calibration remain empirical questions.
- Published benchmarks often assume the true formula and different sampling budgets; their numbers are not CASMI leaderboard scores. Do not hard-code previously discussed performance figures as facts.
- True unseen chemistry cannot be proven simply by absence from PubChem or by using a generative model. MS/MS may not uniquely resolve molecular connectivity. This project generates ranked structural hypotheses rather than experimental proof of a novel compound.
- The user requested a plan, not changes to the existing notebook or a completed training/inference run. Implementation should preserve existing results and explicitly report deviations from this brief.

## 14. Additional scientific references

- MIST — https://www.nature.com/articles/s42256-023-00708-3 ; updated public implementation https://github.com/coleygroup/MIST
- MIST-CF — https://github.com/samgoldman97/mist-cf
- MassSpecGym — https://github.com/pluskal-lab/MassSpecGym
- MSNovelist (fingerprint-guided generation concept) — https://www.nature.com/articles/s41592-022-01486-3
- FRIGID — https://github.com/coleygroup/FRIGID
- MS-GPT — https://github.com/VIKI623/MS-GPT
- MS2Forge — https://github.com/huaqiyao/MS2forge
- DiffMS — https://github.com/coleygroup/DiffMS
- Forward spectrum simulation — https://github.com/coleygroup/ms-pred

**Main principle:** use pretrained generative models to explore structures that are not necessarily present in a fixed database, then select a small ranked set that best explains the measured spectra. Establish a reliable generation-only baseline before integrating a complex retrieval ensemble.
