# Reproducing the paper

Start from the [public repository](https://github.com/Joey-Zhang04/zero-hit-orientation). Use `<repo_root>` for the directory containing `manuscript/`, `src/`, `runs/` and `release/`. Run each block in Bash. The first two blocks use the archived observations. The Linux replay uses a fresh working directory to keep those observations intact.

## Check the observations

From `<repo_root>`, use Python with NumPy. The first check verifies archive hashes, recomputes medians from five repetitions and fits the same relative-error model on the synthetic CSV. The second checks the three-policy timing order, median times, touch counts, peaks, query values and victim inspections.

```bash
python3 manuscript/qa/check_replays.py
python3 runs/rev1_lru_control_20261220/verify.py
```

## Build the paper and extended report

Start in `<repo_root>` with TeX Live (including TikZ, standalone, Libertine and the ACM class dependencies), NumPy, Matplotlib, PyMuPDF and Pillow. Both editions share the sections and bibliography in `manuscript/`. Build there with all three bundled [PVLDB 2027 template files](https://github.com/vldbproceedings/VLDB-Template) in place. LaTeX loads `./acmart.cls` (2026/06/27 v2.19) and `./pvldb.sty`, and BibTeX uses `ACM-Reference-Format.bst` from the same directory.

```bash
set -e
export PATH="$HOME/.local/bin:$HOME/.texlive/bin/universal-darwin:$PATH"
cd manuscript
for file in acmart.cls pvldb.sty ACM-Reference-Format.bst; do
  test -s "./$file"
done
python3 figures/plot_all_figures.py
python3 tables/generate_tables.py
(
  cd figures
  for f in fig0_architecture fig_proof_timeline; do
    pdflatex -halt-on-error -interaction=nonstopmode "$f.tex"
    python3 -c 'import fitz,sys; p=sys.argv[1]; doc=fitz.open(p+".pdf"); doc[0].get_pixmap(dpi=300).save(p+".png")' "$f"
  done
)
for paper in main tech_report; do
  pdflatex -interaction=nonstopmode -halt-on-error "$paper.tex"
  bibtex "$paper"
  pdflatex -interaction=nonstopmode -halt-on-error "$paper.tex"
  pdflatex -interaction=nonstopmode -halt-on-error "$paper.tex"
  if grep -Fq 'Label(s) may have changed' "$paper.log"; then
    pdflatex -interaction=nonstopmode -halt-on-error "$paper.tex"
  fi
  grep -F '(./acmart.cls' "$paper.log"
  grep -F 'Document Class: acmart 2026/06/27 v2.19' "$paper.log"
done
```

## Prepare a clean Linux replay

Start in `<repo_root>` in a new shell. The measurements used an Intel Xeon Platinum 8336C with AVX-512F, g++ 12.2, Python 3.11, NumPy, SciPy, GNU coreutils, gzip, curl, binutils and taskset. Each timed loop uses one core. The original assignments use CPUs 12, 14 and 48. If CPU numbering differs, adjust both the commands and the vector replay script. For the LRU control, pass the same CPU to the launcher and the verifier with `--cpu` (default 12). Timing ratios depend on the machine.

During part of the original vector campaign, Wiki-Talk and Stack Overflow ran concurrently on separate NUMA sockets. The Stack Overflow run resumed after 176 completed rows and finished the remaining 34 without errors.

```bash
set -euo pipefail
root="$PWD"
work=$(mktemp -d)
cp -R src "$work/"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data/direct data/staged
base=https://snap.stanford.edu/data
curl -fsSL "$base/wiki-talk-temporal.txt.gz" -o data/wiki.gz
curl -fsSL "$base/sx-superuser.txt.gz" -o data/super.gz
for g in askubuntu mathoverflow; do
  curl -fsSL "$base/sx-$g.txt.gz" -o "data/direct/$g.gz"
done
python3 src/fetch.py stackoverflow
python3 src/prefix.py > src/stackoverflow.json
cp prefix.bin data/staged/prefix.bin
timeout 600 taskset -c 12 bash src/prepare.sh wiki super askubuntu stackoverflow mathoverflow
```

The Stack Overflow input is the first 10 million events after a stable chronological sort of the full archive. Compare the prepared binary hashes in `inputs/` with the prepared hashes in the archived graph CSV. Gzip container hashes can vary across versions. The first half of the events defines the graph and the training counts for Prefix. The remaining events supply endpoint updates. MathOverflow is supplemental.

## Compile and replay

Continue in the same shell. The wrappers compile the C++20 programs with `g++ -O3 -march=native -std=c++20`. Vector compilation also enables `-fopenmp-simd`. The following commands include the invariant and dynamic checks, the scalar experiments, the vector calibration and test runs, the timestamp control, and result summaries.

```bash
timeout 300 taskset -c 14 bash -c 'bash src/exp001.sh && bash src/dynamic.sh'
timeout 1200 taskset -c 12 bash src/exp002.sh build wiki super askubuntu stackoverflow mathoverflow
timeout 1350 bash src/replay_vector.sh
cpu=12
bash src/lru_control.sh "$cpu"
timeout 120 taskset -c 12 bash src/package.sh 1 2 3
control=runs/rev1_lru_control_20261220
cp "$root/$control/verify.py" "$control/"
python3 "$control/verify.py" --cpu "$cpu"
printf 'Replay results in %s/runs\n' "$work"
```

The seven-method vector comparison uses Static Degeneracy and IVMe as its two topology baselines. Degree appears only in the scalar locality comparison. The vector script first fits the coefficients on synthetic data and checks their digest before the real traces. Each primary graph uses up to two million held-out updates at each width. The plotting and table scripts apply those coefficients to Prefix without retuning. A crossover uses the first strict win on unrounded median replay times.

The general intrusive representation uses unsigned 64-bit timestamps for $U < 2^{64}$. The measured fixed-graph kernel uses signed 32-bit `int` timestamps and loop bounds. No measured trace exceeds $10^8$ updates, well below $2^{31}-1$.

The scalar control uses full chronological traces. On each graph it shuffles the three policies at two capacities within each of five repetitions. The separate counted pass includes each candidate timestamp examined, including the scan through the sampled rank for HF-Mark. HF-LRU scans the full cache and uses FIFO age to break ties. Stable removal preserves survivor order. HF-FIFO takes the head directly. Queue movement contributes to time and is excluded from inspection counts.

To plot a new run, copy the manuscript directory into the clean replay directory and build there. The scripts read the adjacent runs directory. The archived paper uses its own original timings.
