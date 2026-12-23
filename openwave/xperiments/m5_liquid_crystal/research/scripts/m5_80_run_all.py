# M5.80, all checks
# the runner of the packaged scripts of reader A, reader B, the comparison, the four refutation attempts and K-23
# run from the repository root: python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_run_all.py [--check | --write | --pages <folder>]
"""Runs every packaged script of M5.80 in a fixed order, one at a time.

--check (default)  compares each output with the stored file; exit 1 if any differs, fails or cannot run
--write            rewrites the stored outputs (a script that fails or cannot run keeps its stored file)
--pages <folder>   only makes the page texts and the image of Fig. 2 in <folder>, for a script run by hand

The paper (version 4.0) is not in the repository. Its files are looked for at M5_80_PAPER_TXT and M5_80_PAPER_PDF,
by default in the theory folder. The page texts and the figure are made from the PDF, once, in a temporary folder,
with pdftotext and pdftoppm (poppler), unless M5_80_PAGES_DIR names a folder that holds them. Without these files
the scripts that read them are listed as NOT RUN, and their stored outputs are the record.

Five outputs that print passages of the paper at length are kept with the working files, in the folder named by
M5_80_LOCAL_OUTPUTS; where that folder does not hold the file, the line reads NOT STORED, which is not a failure.
K-23 reads two transcripts that are kept with the working files too, M5_80_K23_V40 and M5_80_K23_V41.
"""
import argparse
import difflib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[4]
MODEL = "openwave/xperiments/m5_liquid_crystal"
OUTPUTS = ROOT / MODEL / "research/data/m5_80_outputs"
PAPER = f"{MODEL}/theory/duda_2026-12-22_ldgs_chain_grandparent_to_neutron_stars_v4_0"
TXT = os.environ.get("M5_80_PAPER_TXT", f"{PAPER}/article.txt")
PDF = os.environ.get("M5_80_PAPER_PDF", f"{PAPER}/LdGS_chain_grandparent_to_neutron_stars_v4.0_under20MB-3.pdf")
WORK = f"{MODEL}/research/checkpoints/m5_80"
# outputs that print passages of the release at length with its credits are kept with the working files
KEPT_LOCAL = {"a_k09_search", "a_r07_gprime", "b_k09_counterflow", "b_k22_sweep", "x1_j5_search"}
LOCAL_OUTPUTS = ROOT / os.environ.get("M5_80_LOCAL_OUTPUTS", f"{WORK}/package/held_back_outputs")
K23 = "k23_gate_sentences"
K23_FILES = [ROOT / os.environ.get("M5_80_K23_V40", f"{WORK}/k23/v40/gates_v40.txt"),
             ROOT / os.environ.get("M5_80_K23_V41", f"{WORK}/k23/v41/gates_v41.txt")]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
NAMES = """
    a_k01_ledger a_k02_counts a_k03_modes a_k04_dwaves a_k05_a20 a_k06_nucleon a_k07_ndelta a_k08_kstar
    a_k09_search a_k10_stars a_k11_size a_k12_electron a_k13_powers a_k14_states a_k15_degree a_k16_gv
    a_k17_alpha a_k18_flavour a_k19_share a_k20_wall a_k21_omega a_k22_sweep a_r05_quartic a_r06_ga
    a_r07_gprime a_r08_page3 a_r09_power a_r11_b1 a_r13_size a_r14_share a_r15_wall b_k01_ledger b_k02_counts
    b_k03_chiral b_k04_dwaves b_k05_a02 b_k06_nucleon b_k07_ndelta b_k08_kstar b_k09_counterflow b_k10_stars
    b_k11_size b_k12_equalities b_k13_powers b_k14_states b_k15_degree b_k16_gv b_k17_alpha b_k18_flavors
    b_k19_share b_k20_wall b_k21_omega b_k22_sweep b_kx_d4_rows b_f01_power b_f02_kz b_f03_sigma
    b_f04_isovector b_f12_lift c_d_kstar c_d_scale c_d_second x1_j1_dwaves x1_j2_a20 x1_j3_level x1_j4_ndelta
    x1_j5_search x1_j6_stars x1_j6b_sound x1_j7_size x2_j08_masses x2_j09_degree x2_j10_alpha
    x2_j11_j12_length x2_j13_mass_difference x2_j14_wall x3_j15 x3_j16 x3_j17 x3_j18 x3_j19 x3_j20 x4_check_a
    x4_check_b
    k23_gate_sentences
""".split()
NEED_TXT = {"b_k09_counterflow", "b_k22_sweep", "x1_j5_search"}
NEED_PAGES = {"a_k09_search", "a_k22_sweep", "a_r07_gprime", "a_r08_page3", "x3_j20"}


def make_pages(folder):
    """One text file for each page, and Fig. 2 (p. 5) as a gray image at 600 dpi, cut to the figure."""
    folder.mkdir(parents=True, exist_ok=True)
    pdf = str(ROOT / PDF)
    text = subprocess.run(["pdftotext", "-layout", pdf, "-"], check=True, capture_output=True).stdout.decode("utf-8")
    for i, page in enumerate(text.split("\f")[:283], 1):
        (folder / f"p{i:03d}.txt").write_text(page, encoding="utf-8")
    subprocess.run(["pdftoppm", "-r", "600", "-f", "5", "-l", "5", "-gray", "-x", "400", "-y", "3500", "-W", "2200",
                    "-H", "2400", "-singlefile", pdf, str(folder / "fig2_600dpi")], check=True)


def main():
    ap = argparse.ArgumentParser(description="Runs the packaged scripts of M5.80.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with the stored outputs (default)")
    mode.add_argument("--write", action="store_true", help="rewrite the stored outputs")
    mode.add_argument("--pages", metavar="FOLDER", help="only make the page texts and the figure in FOLDER")
    a = ap.parse_args()
    can_make = (ROOT / PDF).is_file() and shutil.which("pdftotext") and shutil.which("pdftoppm")
    if a.pages:
        if not can_make:
            sys.exit("the PDF of the paper, pdftotext or pdftoppm is missing")
        make_pages(Path(a.pages))
        return 0

    env = dict(os.environ, M5_80_PAPER_TXT=str(ROOT / TXT), **{t: "1" for t in THREADS})
    count = dict.fromkeys(("SAME", "DIFFERS", "WRITTEN", "NOT STORED", "FAILED", "NOT RUN"), 0)
    with tempfile.TemporaryDirectory() as tmp:
        have_pages = True
        if "M5_80_PAGES_DIR" in os.environ:
            env["M5_80_PAGES_DIR"] = str(Path(os.environ["M5_80_PAGES_DIR"]).resolve())
            print("pages: taken from the folder named by M5_80_PAGES_DIR")
        elif can_make:
            make_pages(Path(tmp))
            env["M5_80_PAGES_DIR"] = tmp
            print("pages: made from the PDF of the paper with pdftotext and pdftoppm, in a temporary folder")
        else:
            have_pages = False
            print("pages: not made (the PDF of the paper, pdftotext or pdftoppm is missing)")
        have_txt = (ROOT / TXT).is_file()
        if a.write:
            OUTPUTS.mkdir(parents=True, exist_ok=True)
        for short in NAMES:
            name = f"m5_80_{short}"
            if (short in NEED_TXT and not have_txt) or (short in NEED_PAGES and not have_pages):
                count["NOT RUN"] += 1
                print(f"{name:34} NOT RUN (the paper is not here)")
                continue
            if short == K23 and not all(p.is_file() for p in K23_FILES):
                count["NOT RUN"] += 1
                print(f"{name:34} NOT RUN (the transcripts are not here)")
                continue
            args = [str(p) for p in K23_FILES] if short == K23 else []
            r = subprocess.run([sys.executable, "-I", "-B", str(SCRIPTS / f"{name}.py"), *args], cwd=ROOT, env=env, capture_output=True)
            stored = (LOCAL_OUTPUTS if short in KEPT_LOCAL else OUTPUTS) / f"{name}.out.txt"
            if r.returncode:
                word = note = "FAILED"
            elif short in KEPT_LOCAL and not (LOCAL_OUTPUTS.is_dir() if a.write else stored.is_file()):
                word, note = "NOT STORED", "NOT STORED (output kept with the working files)"
            elif a.write:
                stored.write_bytes(r.stdout)
                word = note = "WRITTEN"
            else:
                old = stored.read_bytes() if stored.is_file() else b""
                word = note = "SAME" if stored.is_file() and old == r.stdout else "DIFFERS"
                if word == "DIFFERS":
                    x, y = (b.decode("utf-8", "replace").split("\n") for b in (old, r.stdout))
                    n = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes() if tag != "equal")
                    note = f"DIFFERS, {n} lines" if stored.is_file() else "DIFFERS, no stored file"
            count[word] += 1
            print(f"{name:34} exit {r.returncode}  {note}", flush=True)
    print(f"total: {len(NAMES)} scripts, " + ", ".join(f"{n} {w}" for w, n in count.items() if n))
    return 1 if count["DIFFERS"] or count["FAILED"] or count["NOT RUN"] else 0


if __name__ == "__main__":
    sys.exit(main())
