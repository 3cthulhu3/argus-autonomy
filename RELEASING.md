# Releasing v2.6.0

A correction and results release. It withdraws v2.0's "332 of 396" forecast verdict (E36) and states the georeferencing assumption behind every false-alert rate of v1.1-v2.0. There is no v2.5 release: that number belongs to the active-front test, which has no result yet.

1. **Merge** the pull request `release/v2.6.0` → `main` with a merge commit. The v2.6 results are already in `main` (pull request #18).
2. **Check the date** in `CITATION.cff` (`date-released`); if the release happens on another day, it is corrected in step 4.
3. **Release:** *Releases → Draft a new release*, tag `v2.6.0` on `main`, title "v2.6.0 — two corrections: georeferencing error and the v2.0 forecast verdict". Zenodo archives it under the concept DOI 10.5281/zenodo.23326083.
4. **Close the loop:** once Zenodo has minted the version DOI, add it to `CITATION.cff` (`identifiers`) and to the README's Citation section. Do not cut another release for this.

The v2.2 draft protocol is in `main` since pull request #15, but it is not frozen and is not a result of this release.

---

# Releasing v2.4.0

A results release: v2.4, the first test against measured fires (RxCADRE 2012 WASP; 1 of 5 expectations held). It also carries the v2.3.0 version DOI, which was on the unmerged branch `docs/doi-v2.3.0`; that branch is superseded and can be deleted.

1. **Merge** the pull request `v2.4/real-data` → `main` with a merge commit, not a squash or rebase. The protocol commit c322ade must stay in `main`'s history, because it is the pre-registration record.
2. **Check the date** in `CITATION.cff` (`date-released`); if the release happens on another day, it is corrected in step 4.
3. **Release:** *Releases → Draft a new release*, tag `v2.4.0` on `main`, title "v2.4.0 — first test against measured fires: a pre-registered, mostly negative result". Zenodo archives it under the concept DOI 10.5281/zenodo.23326083.
4. **Close the loop:** once Zenodo has minted the version DOI, add it to `CITATION.cff` (`doi:` and `identifiers`) and to the README's Citation section. Do not cut another release for this.

The v2.2 draft protocol (fraternal twin) stays on its own draft pull request and is not part of this release.

---

# Releasing v2.3.0

A results release: v2.3 (targeted observation, not adopted). It also carries v2.1.1, which was merged but never tagged.

1. **Merge** pull request #14 (`design/v2.2-v2.3-drafts` → `main`) with a merge commit, not a squash or rebase. The protocol commit 4c0f9b8 and the deviation commit b26ed65 must stay in `main`'s history, because they are the pre-registration record.
2. **Check the date** in `CITATION.cff` (`date-released`) and correct it if the release happens on another day.
3. **Release:** *Releases → Draft a new release*, tag `v2.3.0` on `main`, title "v2.3.0 — where the drone looks: a pre-registered negative result". Zenodo archives it under the concept DOI 10.5281/zenodo.23326083.
4. **Close the loop:** once Zenodo has minted the version DOI, add it to `CITATION.cff` (`doi:` and `identifiers`) and to the README's Citation section. Do not cut another release for this.

The v2.2 draft protocol (fraternal twin) lives on its own branch, `design/v2.2-fraternal-twin`, and is not part of this release.

---

# Releasing v2.1.1

A correction release: statistics only, no change to code that produces results.

1. **Merge** the pull request `fix/v2.1.1-clustered-stats` → `main` once CI is green.
2. **Release:** tag `v2.1.1` on `main`, title "v2.1.1 — scenario-level inference for v2.1". `CITATION.cff` points at the concept DOI until step 3.
3. **Close the loop:** add the version DOI to `CITATION.cff` and the README's Citation section.

---

# Releasing v2.1.0

1. **Merge** pull request #11 (`v2.1/assimilation-regime` → `main`) once CI is green.
2. **Release:** tag `v2.1.0` on `main`, title "v2.1.0 — drone data into a physical forecast, and a regime signal". Zenodo archives it under the concept DOI 10.5281/zenodo.23326083. `CITATION.cff` points at the concept DOI until step 3.
3. **Close the loop:** once Zenodo has minted the version DOI, add it to `CITATION.cff` (`doi:` and `identifiers`) and to the README's Citation section. Do not cut another release for this.

The technical report (`docs/report/`) still covers v1.0–v1.1; v1.2–v2.1 are documented in `docs/design/`.

---

# Releasing v2.0.0

1. **Merge** the pull request `design/v2.0-detect-respond` → `main` once CI is green.
2. **Release:** tag `v2.0.0` on `main`, title "v2.0.0 — detection and response around the decision test". Zenodo archives it under the concept DOI 10.5281/zenodo.23326083.
3. **Close the loop:** once Zenodo has minted the version DOI, add it to `CITATION.cff` (`doi:` and `identifiers`) and to the README's Citation section. Do not cut another release for this.

The technical report (`docs/report/`) still covers v1.0–v1.1; v1.2–v2.0 are documented in `docs/design/`.

---

# Releasing v1.1.0

v1.0.0 is already public, so only these steps remain.

1. **Merge** pull request #1 (`design/v1.1-decoys` → `main`) once CI is green.
2. **Check the date** in `CITATION.cff` (`date-released`) and correct it if the release happens on another day.
3. **Zenodo:** if the toggle was enabled for v1.0.0, nothing to do; Zenodo archives every new release under the same concept DOI. If it was not, enable it *now*, before step 4.
4. **Release:** *Releases → Draft a new release*, tag `v1.1.0` on `main`, title "v1.1.0 — decoy discrimination and a calibrated decision", attach `docs/report/report.pdf`.
5. Put the new **version DOI** into the README's Citation section.

Everything below is the original v1.0.0 checklist, kept for reference.

---

# Releasing v1.0.0

A one-time checklist, from a local folder to a citable DOI.

## 0. Before anything is public

- [ ] **IP.** Confirm that the code was not written under a HiWi or employment contract, and that no university, incubator or other agreement claims it. If in doubt, ask before publishing; a public repository cannot be un-published in practice.
- [ ] **Placeholders.** Find every placeholder:
  ```bash
  grep -rn "GIVEN-NAME\|FAMILY-NAME\|YOUR-USERNAME" --exclude-dir=.git .
  ```
  Replace them with your real values in these files:
  - `CITATION.cff`
  - `.zenodo.json`
  - `docs/report/report.tex` (`\authorname`, `\repourl`)
  - `NOTICE` and `pyproject.toml` (the copyright holder and author, currently `d3st`)
- [ ] **Rebuild the report** (the `.pdf` is committed so readers need no LaTeX):
  ```bash
  cd docs/report && pdflatex report.tex && pdflatex report.tex && cd -
  ```
- [ ] **Re-run the tests:** `pytest -q`

If you change any code, re-run all four experiment scripts before release:
```bash
python experiments/run_benchmark.py --seeds 100
python experiments/calibrate_prediction.py --seeds 50
python experiments/ablation_prior_tempering.py --seeds 100
python experiments/make_media.py
python experiments/make_report_tables.py
```
Then update the README numbers from `results/summary.md` and rebuild the report.

## 1. GitHub

```bash
git remote add origin https://github.com/3cthulhu3/argus-autonomy.git
git push -u origin main
```
Then:
- On the *Actions* tab, wait for CI to go green.
- In *About*, add a one-line description and the topics `wildfire`, `uav`, `active-perception`, `informative-path-planning`.

## 2. Zenodo, which must come *before* the GitHub release

1. Log in at zenodo.org with your GitHub account.
2. Under *Settings → GitHub*, flip the toggle for `argus-autonomy`.

Zenodo only archives releases that are made *after* the toggle is on.

## 3. Release

On GitHub, go to *Releases → Draft a new release*:
- tag `v1.0.0`;
- title "v1.0.0 — first public release";
- attach `docs/report/report.pdf`.

Within a few minutes Zenodo mints two DOIs:
- the **version DOI**, which identifies v1.0.0 specifically. Cite this one.
- the **concept DOI**, which always resolves to the latest version.

## 4. Close the loop

- [ ] Add the DOI badge Zenodo shows you to the top of `README.md`.
- [ ] Add `doi: 10.5281/zenodo.XXXXXXX` to `CITATION.cff`, then commit and push. Do not cut another release for this.
- [ ] Open the repository in a private browser window and check three things:
  - the GIF renders;
  - the report link works;
  - the commands in *Run it* work from a fresh clone.
