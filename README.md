# Enveda CASMI 2026 — Molecule ID From Mass Spectra

## Project introduction

Enveda hosts the 2026 Critical Assessment of Small Molecule Identification (CASMI) as a Kaggle competition. The challenge is to predict the two-dimensional structures of small molecules detected in complex biological extracts from liquid chromatography–tandem mass spectrometry (LC–MS/MS) data. Mass spectrometry can detect many natural products in a single sample. Identifying those compounds is harder when reference spectra are scarce or their structures have never been reported. Better computational identification could help prioritise compounds for experimental follow-up in drug discovery and biomarker research. [Official competition overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview)

In an MS/MS experiment, the instrument selects a precursor ion, fragments it at a specified collision energy, and records the mass-to-charge ratios (m/z) and intensities of the resulting ions. This project will use one or more spectra per molecule, together with acquisition metadata such as the precursor m/z and adduct, to produce a ranked list of up to 25 candidate structures encoded as SMILES. Kaggle scores the rank of the first correct structure for each molecule using mean reciprocal rank at 25 (MRR@25). [Official task and scoring](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation)

## Project approach

A known adduct lets us estimate the neutral monoisotopic mass from the precursor m/z. Mass and molecular formula narrow the search, while fragment ions and neutral losses provide clues about substructures. Isomers can share a formula and some fragments. We will test whether combining spectra acquired at different collision energies, with different adducts, or in different ionisation modes improves on using the strongest single spectrum.

| Hidden test scenario | Initial approach |
| --- | --- |
| The structure has a public reference spectrum | Search the spectral library within a mass window and score each structure using multiple query spectra |
| The structure is catalogued and has no public reference spectrum | Retrieve candidates from a structure database and distinguish isomers using predicted molecular fingerprints or theoretical fragments |
| The structure is novel and absent from public structure databases | Generate candidates under mass and molecular formula constraints and evaluate them using the same ranking pipeline |

The organisers keep the proportions of these scenarios hidden. The first version will focus on spectral and structure database search. Candidate coverage measures how often the correct structure enters the candidate set. Top-1 accuracy and MRR@25 show how well the pipeline ranks those candidates. Low coverage calls for better retrieval. High coverage paired with low Top-1 accuracy calls for better ranking. We will evaluate structure generation on molecules outside the candidate databases before adding it to the submission. [Competition data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

### Scoring and submission format

- **MRR@25 gives each molecule equal weight.** A first correct candidate at rank 1, 2, or 25 contributes 1, 0.5, or 0.04, respectively. A molecule with no correct candidate among the first 25 contributes zero.
- **Matching uses atom connectivity after tautomer canonicalisation.** The official scorer uses RDKit 2026.03.3 to canonicalise the predicted and reference tautomers, then compares the first block of each InChIKey (InChIKey14). We will use this identity rule for validation splits, candidate deduplication, and scoring, and check that it agrees with the supplied `inchikey14` values. [Official scoring notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank)
- **`submission.csv` has the columns `molecule_id` and `smiles`.** Each test molecule appears exactly once. Its candidate SMILES are ordered from most to least likely and joined by semicolons in a single field. [Submission format](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation)

## Local data

The data live in `../data/` relative to this repository. The counts and columns below were verified from local Parquet metadata and the submission template.

| File | Verified local contents | Use |
| --- | --- | --- |
| `train.parquet` | 2,539,608 spectra, 18 columns, about 3.03 GB | Build the reference library, create validation splits, and train models. Labels are in `normalized_smiles`, with additional fields including `inchikey14`, `molecular_formula`, and `ingest_lib` |
| `test.parquet` | 1,213 spectra, 12 columns, about 4.85 MB | Group spectra by `molecule_id` and track individual spectra by `spectrum_id`. Kaggle replaces this file with the hidden test data when rerunning the submission |
| `sample_submission.csv` | 400 unique molecule IDs and two columns | Check the submission format. At inference time, read the molecule IDs from the test file supplied to the notebook |

The `ms2_mzs` and `ms2_normalized_intensities` arrays align peak by peak. The `collision_energy_ev` field is also a list. The training file spans several libraries and instruments and omits the two test ID columns. The organisers provide training-derived spectra in the local test file, so it serves as a check of file handling, aggregation, and submission formatting. Separate validation splits built from the training data will measure generalisation. [Competition data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

## Work plan

### 1. Audit the data and preprocess spectra

Profile the data by source library (`ingest_lib`), instrument, ionisation mode, adduct, collision energy, and mass range. Check for missing values, misaligned peak arrays, unusual intensities, duplicate spectra, and structures shared across libraries. Use known training structures to verify adduct-specific mass conversions and characterise mass errors before choosing retrieval tolerances. The training-only fields `molecular_formula` and `precursor_error_ppm` can support the audit. At inference time, derive formula hypotheses and candidate mass errors from the observed spectra, precursor metadata, and candidate structures.

### 2. Build validation splits and diagnose errors

Fix the random seeds and save the split manifests. For the reference-spectrum scenario, hold out query spectra from natural-product or timsTOF sources where possible, keep independent spectra for the same structure in other sources, and exclude duplicates. For the scenario without a reference spectrum, remove all spectra of the held-out structure from training and reference libraries using the official structure identity rule, while keeping its existing entry in a fixed version of the structure database. To simulate a novel structure, also exclude the correct structure from the retrieval database. Use a scaffold holdout as an additional check of structural generalisation.

Report MRR@25 and hit rates at ranks 1, 5, and 25 for each scenario. Measure candidate coverage after mass filtering and before reranking. Record the first step at which the correct structure drops out, and break down errors by source, adduct, and number of query spectra. For close comparisons, estimate the uncertainty in MRR differences with a paired bootstrap over validation molecules.

### 3. Establish a spectral search baseline

Build a reference index from the competition training set. Narrow the search by ionisation mode, adduct, and a precursor mass window. Implement cosine spectral similarity first, then compare it with modified cosine similarity, which also allows peak matches shifted by the precursor mass difference. Aggregate matching reference spectra by structure. Compare the strongest single query spectrum with evidence combined across spectra, and check whether structures with more reference spectra gain a systematic ranking advantage. The baseline should produce ranked candidates and validation metrics from the input spectra in a reproducible run.

### 4. Expand the candidate set and rerank structures

Build an index of structures from the training labels and evaluate how much candidate coverage improves when adding COCONUT. Evaluate other structure sources and their indexing costs if coverage remains low. Retrieve by neutral mass and test molecular formula filtering as a separate step, since a wrong formula can discard the correct structure. Predict molecular fingerprints from spectra to score candidates without reference spectra. Combine fingerprint agreement, spectral similarity where available, mass error, fragment matches, and agreement across query spectra. Start with fixed weights and test a learned ranker using out-of-fold features if validation shows room for improvement. [COCONUT database](https://coconut.naturalproducts.net/about)

### 5. Evaluate de novo structure generation

On validation molecules outside the retrieval database, test SMILES generation constrained by precursor-derived mass and formula hypotheses. Filter invalid, duplicate, and mass-inconsistent structures. Use the same scoring pipeline to compare results with and without generated candidates. Record any new correct hits, changes in the rank of high-confidence retrieval candidates, and inference time. Use the results on held-out molecules to decide whether to include generated candidates in the final pipeline.

### 6. Make the workflow reproducible and prepare the submission

On QUT's Aqua HPC, read selected Parquet columns in batches. Use the login node for metadata checks and small samples, and submit full data audits, index builds, and training jobs through `mqsub`. Record data and model versions, source information, split manifests, and experiment parameters. Keep the raw competition files outside the repository. Before adding external data or weights, check access and licensing for the specific release and any underlying training data. [Competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) · [Host guidance on licensing](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359)

Kaggle submissions run in a notebook with internet access disabled and a nine-hour limit on either CPU or GPU. Use the local test example to check output formatting, then verify offline dependencies, end-to-end inference, and runtime on Kaggle. Check that the CSV covers every test ID exactly once and contains valid, deduplicated SMILES within the candidate limit. [Kaggle notebook requirements](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/code-requirements)

## Proposed schedule

| Target dates | Deliverable | Completion criteria |
| --- | --- | --- |
| 23–26 November | Data audit, fixed validation splits, and local scorer | Verify spectrum fields and structure identities, and check the local scorer against examples evaluated with the official implementation |
| 27 November–2 December | Spectral search baseline and first offline notebook | Report candidate coverage and MRR@25 for each scenario and generate a valid CSV from the test example |
| 3–9 December | Structure search, reranking, and multi-spectrum comparisons | Measure each change in candidate coverage, Top-1 accuracy, and MRR@25, then select the main pipeline using validation results |
| 10–14 December | Final notebook and reproducibility record | Complete an offline Kaggle run and submission checks, and include de novo generation if validation shows an improvement |

Kaggle lists 7 December 2026 as the entry and team merger deadline and 14 December 2026 as the final submission deadline. Both close at 11.59 pm UTC. [Official timeline](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/timeline)

The local data inventory and project plan are complete. The first implementation milestone is to reproduce official scoring, fix the validation splits, and establish the spectral search baseline.
