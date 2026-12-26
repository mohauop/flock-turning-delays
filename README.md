# Turning delays in flocks

**Read the paper: [Who turns first is not who leads: Turning delays cannot tell leadership from reaction time in
flocks](preprint/who-turns-first-is-not-who-leads.pdf)** (PDF, 16 pages), by Mohammed Nadir Bettahar. Preprint, version 3,
December 26, 2026, not peer reviewed. This repository also holds the code and all results of the study.

When a flock of pigeons turns, some birds turn a moment before the others. Nagy et al. (Nature 464, 890, 2010) read these
delays as leadership. Do they show who leads?

What we find:

1. A delay is a distance divided by a speed. Who flies in front turns first, whoever decides.
2. Simulated flocks in which nobody leads and flocks in which one bird decides everything both give the delays, the order
   without loops, and the ranking that were published as evidence for a hierarchy. The delays cannot tell them apart.
3. A more direct measure ("pull") can. By this measure the pigeons did not follow a single bird. On average, one bird held
   at most about a third of all influence, and no leader at all fits as well.
4. Which birds have more influence cannot be read from such recordings. Turning single birds at random times would show it.
   A first experiment of this kind exists (Wang et al., J. Integr. Neurosci. 19, 443, 2020). We estimate how many turns it
   takes.

> **Made with AI.** Most of this work, including the code, was done by a generative AI system (Claude Opus 5.6, Anthropic)
> at the request of the author, in December 2026. The author has read the paper, run part of the code again, compared the main
> references, and checked the derivations in Appendix A by hand. No independent expert has reviewed it yet. Please check it
> before you rely on it.

| Folder | What is in it |
|---|---|
| `preprint/` | the paper as a PDF |
| `code/` | everything needed to repeat the work |
| `results/` | the output of every step. The `.json` files hold the results, the `.pkl` files hold single simulated flights |

The `.pkl` files are Python pickles. Loading a pickle can run code, so load only files that you trust, or make them again with
the scripts.

## Data

The GPS records are not included. Download them from https://coordinatedflock.elte.hu/ and unpack them:

* the 2010 set (`trajectoriesD1.zip`), sha256 `7b7f6636c0d8eba49dfb788a86da841216018cddf579984d974682e8affe7d2d`
* the 2013 set (`trajectoriesD2.zip`), sha256 `715a3b91d31c0678be8ab5170ce824d25480ce061c1665b1f71733bc52384f34`

The site asks users to cite Nagy et al. 2010 (doi:10.1038/nature08891), Nagy et al. 2013 (doi:10.1073/pnas.1305552110) and
Yomosa et al. 2015 (doi:10.1371/journal.pone.0140558).

## Run everything again

`pip install -r requirements.txt` (Python 3.13). Set the environment variable `WORKERS` to the number of processes (default 5).
The scripts run at low priority, so that you can keep using the computer. If other programs need the whole processor, they
get almost no time; then set `PRIORITY=normal`. Run these in the `code` folder, in this order:

| Step | Command | Rough time, 5 workers | Writes |
|---|---|---|---|
| 0 | `python pigeons.py <folder D1> <folder D2> pigeons.npz` | 1 min | `pigeons.npz` |
| 1 | `python run_real.py pigeons.npz` | 2 min | `flights.pkl`, `real.json` |
| 2 | `python run_copies.py` | 30 min | `copies.json`, `copies_*.pkl` |
| 3 | `python run_theory.py` | 2 min | `theory.json` |
| 4 | `python run_leaders.py` | 3 min | `leaders.json` |
| 5 | `python run_distance.py pigeons.npz` | 5 min | `distance.json` |
| 6 | `python run_ranks.py` | 5 min | `ranks.json` |
| 7 | `python run_push.py` | 10 min | `push.json` |
| 8 | `python run_checks.py pigeons.npz` | 5 min | `checks.json` |
| 9 | `python run_orders.py pigeons.npz` | 2 min | `orders.json` |
| 10 | `python run_quiet.py pigeons.npz` | 5 min | `quiet.json` |
| 11 | `python run_limit.py` | 1 min | `limit.json` |
| 12 | `python figures.py` and `python paper_numbers.py` | 1 min | the five figures; all numbers and tables of the paper |

The results are already here, so step 12 also works on its own. The simulations use fixed random seeds: a second run gives the
same numbers, up to rounding.

## Check your own tracks

`python check_tracks.py tracks.csv` takes any table with the columns time (s), animal, x (m), y (m), measures the turning
delays, and flies groups of equals along the same turns for comparison. If the copies look like your tracks, the delays are
no evidence for leaders. `python check_tracks.py --help` lists the settings.

## The code in one minute

* `delays.py`: the delay method of 2010: delays, arrows, loops, the test against random arrows, ranks
* `theory.py`: the lag equation
* `flock.py`: simulated flocks in which we decide who influences whom and how fast each bird reacts
* `study.py`: copies of the real flights (the list `KINDS` explains every kind), and the analysis that real flights and
  copies go through
* `influence.py`: pull, the direct measure of influence
* `turning.py`, `pigeons.py`, `common.py`: helpers

## Versions of the paper

* **Version 3** (December 26, 2026) says in the AI Use Disclosure that the author has checked every step of the derivations in
  Appendix A by hand, with notes prepared by the AI system. Nothing else has changed.
* **Version 2** (December 26, 2026) corrects one sentence in Appendix A and the argument in Sec. V D that used it. Version 1
  said about birds of equal influence that start turns on their own: the delay between two of them is never longer than their
  response times. This is only true if all birds watch each other equally. If each bird watches only a few others, delays can
  add up from bird to bird. A few other sentences are more exact now, and Eq. (A8) is new. All numbers and the main results are
  the same.
* **Version 1** (December 26, 2026) was the first version. All versions are in the history of this repository.

## How to cite

M. N. Bettahar, Who turns first is not who leads: Turning delays cannot tell leadership from reaction time in flocks, preprint,
version 3 (December 26, 2026), https://github.com/mohauop/flock-turning-delays

## License

The code and the results in this repository are under the MIT license (see `LICENSE`). The license does not cover the paper:
the PDF in `preprint/` is © 2026 Mohammed Nadir Bettahar, all rights reserved. It does not cover the GPS records of the pigeons
either, which are not part of this repository.
