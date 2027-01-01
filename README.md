# Botnet Detector

Detects botnet traffic in CTU-13 network flows and tests how well models
transfer to malware and captures they were not trained on.

![Cross-family results](grid.png)

Each row is the training family and each column the test family. The diagonal
is a random split within one capture, so it is optimistic.

## Findings

- **Transfer depends on direction.** A logistic model trained on Virut caught
  96% of Neris but 9% of Rbot (scenario 10).
- **Why Rbot was missed.** Those flows are an ICMP flood with a very high flow
  rate, one destination and no ports. Replacing its three per-minute counts with
  typical Virut botnet values raised detection from 9% to 100%. The same swap
  raised alerts on normal flows from 8.5% to 100%, so the model relies almost
  entirely on those counts.
- **Training on more families** gave a small average gain on later captures,
  with more flow-level false alarms.

## Final test (scenarios 1, 3, 4, 13)

Original: logistic regression trained on Virut. Combined: random forest without
per-minute counts, trained on seven families.

| Capture | Original recall / FPR | Combined recall / FPR |
|---|---|---|
| 1 (Neris) | 92.0% / 2.5% | 56.2% / 3.7% |
| 3 (Rbot) | 99.5% / 0.8% | 98.0% / 0.4% |
| 4 (Rbot) | 56.2% / 1.0% | 99.1% / 2.5% |
| 13 (Virut) | 77.9% / 1.1% | 93.2% / 1.4% |

These are new captures of families the combined model had trained on.

## Alerts per machine

A machine is alerted if, in one minute, it has at least 10 flows and more than
half are flagged.

| Model | Infected machines caught | Normal machines alerted |
|---|---|---|
| Original | 4 of 5 | 7 of 88 |
| Combined | 4 of 5 | 0 of 88 |

Counts are summed over the four test captures, so a machine can appear more
than once. Time to first alert ranged from 2 minutes to about 30 hours.

## Method

- Labels: `From-Botnet` is positive, `From-Normal` is negative, all else is
  dropped from training and scoring.
- Per-minute counts are computed per source address, including background flows.
  Addresses are never used as model features.
- The combined setup was chosen by leaving one family out at a time: highest
  average recall with average false positive rate under 5%. The choice was close.

## Limitations

- All captures come from one university network in 2011.
- Background traffic is unverified and not scored, so real false alarm rates
  could be quite different.
- There are few infected and normal machines.
- Slow detection in scenarios 3 and 4 is unexplained.
- A train/test file mix-up and a label filtering error were found and fixed
  before these results.

## Reproduce

Download the `.binetflow` file from `detailed-bidirectional-flow-labels` in each
CTU-13 capture (https://www.stratosphereips.org/datasets-ctu13) and rename it:

| Capture | 42 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 | 53 | 54 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `scenarioN.binetflow` | 1 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 13 |

Then, in Windows PowerShell:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python run_all.py