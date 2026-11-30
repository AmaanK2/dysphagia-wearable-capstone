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

Updated 27 Nov 2026: retrained on 23 labelled sessions (65 coughs, 62 talking bouts, 47 minutes), up from 13 sessions with 5 coughs and 14 talking bouts.

**Throat-dataset test speakers** (never trained on), one window per clip: **79.6% accuracy** (77.0% balanced; was 81.3%).

| True ↓ / predicted → | Swallow | Cough | Talking | Throat clear | Nothing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swallow | **91%** | 7% | 1% | 0% | 1% |
| Cough | 11% | **74%** | 8% | 4% | 3% |
| Talking | 4% | 4% | **87%** | 4% | 2% |
| Throat clear | 0% | 14% | 26% | **55%** | 5% |

The dataset's authors report about 96% with their full 6.4 kHz signal. Our IMU only captures vibration below ~450 Hz, so throat clear is the hardest class.

**Our recordings, leave one participant out** (47 minutes), replayed through the live alert logic:

| Training data | Coughs caught | Talking bouts caught | False alerts/min (cough / talking / throat clear) |
| --- | ---: | ---: | --- |
| Throat dataset only | 44 / 65 | 19 / 62 | 0.30 / 0.17 / 0.23 |
| **Throat dataset + our recordings (shipped)** | **62 / 65** | **41 / 62** | **0.40 / 0.74 / 0.09** |
| Previous model (13 sessions) | 3 / 5 | 9 / 14 | 0.46 / 0.54 / 0.14 |

- **Coughs are now reliable:** 95% caught, against 68% with the throat dataset alone.
- **Talking is caught about two-thirds of the time (66%),** about the same rate as before (64%) but now measured on 62 bouts instead of 14. Our recordings still matter most here: 41/62 with them vs 19/62 without.
- **False alerts total 1.2/min.** Many may be real events: sessions were labelled one event type at a time, so unlabelled talking or coughs count as false alerts here.
- **Raising the alert threshold to 0.8** lowers false alerts to 0.85/min and still catches 59/65 coughs, but talking drops to 31/62, so the shipped model keeps 0.5.

Each alert also gets a start–end interval. Median overlap with the labelled event is 0.74 for coughs and 0.83 for talking bouts.

## Limits and next steps

- **Still no throat clears** of our own, and only 3 people.
- **Label everything in mixed sessions,** so false alerts can be told apart from real unlabelled events. Then record dedicated cough, talking and throat-clear sessions on several more people.
- **The mic could help:** adding mic features would likely separate cough from throat clear better, but the throat dataset has no microphone channel to train them from.

## Reproduce

```sh
python download_data.py --throat
python data_collection/train_events.py     # ~10 min; writes models/events.json and evaluation.json
```
