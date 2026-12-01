# Cough, talking and throat-clear detection

Swallow Studio's Live Session runs a second detector next to the swallow detector. Every 0.1 s, an IMU-only classifier labels the last 0.5 s as **swallow, cough, talking, throat clear or nothing**. Swallow alerts still come from the swallow detector; this classifier adds the other three event types. It uses only the IMU, so it keeps working through microphone dropouts.

Code: `data_collection/events.py` (features, model, alert logic) and `data_collection/train_events.py` (training and evaluation). Model: `data_collection/models/events.json`.

## Data

| Source | Swallow | Cough | Talking | Throat clear |
| --- | ---: | ---: | ---: | ---: |
| Our recordings (reviewed labels, 14 sessions) | 154 | 5 | 14 intervals | 0 |
| Throat dataset ([Zenodo 12630148](https://zenodo.org/records/12630148)), training speakers | 2,028 | 1,984 | 2,107 | 2,089 |
| Throat dataset, test speakers (5 languages) | 161 | 150 | 333 | 148 |

Our unlabelled windows, away from any label or marker, serve as the "nothing" class.

**Adapting the throat clips** (0.625 s, single-axis, 6.4 kHz):
- **Resampled** to our IMU's measured 904.5 Hz.
- **Rescaled and equalised:** a gain and an 8-band equaliser are fitted so that the average swallow and talking windows match ours.
- **Matched to our 3-axis IMU:** each of our windows is reduced to its main vibration direction, so a single-axis clip and our 3-axis IMU produce the same kind of signal.
- **Weighting:** each class carries equal weight in training, split evenly between the two datasets where both have it.

**Features:** loudness, 8 spectral bands (5–450 Hz), spectral shape, a 10-step energy envelope, crest factor, kurtosis, zero-crossing rate and voicing (periodicity at 80–300 Hz).

## Results

Updated 1 Dec 2026: retrained on 29 labelled sessions from 5 people (83 coughs, 81 talking bouts, 60 minutes), up from 23 sessions from 3 people (65 coughs, 62 talking bouts). Sessions with no reviewed labels are skipped.

**Throat-dataset test speakers** (never trained on), one window per clip: **80.8% accuracy** (78.0% balanced; was 79.6%).

| True ↓ / predicted → | Swallow | Cough | Talking | Throat clear | Nothing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swallow | **91%** | 7% | 1% | 0% | 1% |
| Cough | 11% | **79%** | 6% | 4% | 1% |
| Talking | 4% | 3% | **89%** | 3% | 1% |
| Throat clear | 0% | 16% | 30% | **53%** | 2% |

The dataset's authors report about 96% with their full 6.4 kHz signal. Our IMU only captures vibration below ~450 Hz, so throat clear is the hardest class.

**Our recordings, leave one participant out** (60 minutes), replayed through the live alert logic:

| Training data | Coughs caught | Talking bouts caught | False alerts/min (cough / talking / throat clear) |
| --- | ---: | ---: | --- |
| Throat dataset only | 35 / 83 | 12 / 81 | 0.30 / 0.12 / 0.13 |
| **Throat dataset + our recordings (shipped)** | **77 / 83** | **47 / 81** | **0.42 / 0.83 / 0.02** |
| Previous model (23 sessions, 3 people) | 62 / 65 | 41 / 62 | 0.40 / 0.74 / 0.09 |

- **Coughs hold up on new people:** 93% caught (was 95% on 3 people), against 42% with the throat dataset alone.
- **Talking is caught 58% of the time** (was 66%); the new people's talking bouts are harder. Our recordings still matter most here: 47/81 with them vs 12/81 without.
- **False alerts total 1.3/min.** Many may be real events: sessions were labelled one event type at a time, so unlabelled talking or coughs count as false alerts here.
- **Raising the alert threshold to 0.8** lowers false alerts to 0.95/min and still catches 75/83 coughs, but talking drops to 40/81, so the shipped model keeps 0.5.

Each alert also gets a start–end interval. Median overlap with the labelled event is 0.76 for coughs and 0.83 for talking bouts.

## Limits and next steps

- **Still no throat clears** of our own, and only 3 people.
- **Label everything in mixed sessions,** so false alerts can be told apart from real unlabelled events. Then record dedicated cough, talking and throat-clear sessions on several more people.
- **The mic could help:** adding mic features would likely separate cough from throat clear better, but the throat dataset has no microphone channel to train them from.

## Reproduce

```sh
python download_data.py --throat
python data_collection/train_events.py     # ~10 min; writes models/events.json and evaluation.json
```
