<h1 align="center">🍻 Detecting drunkenness from a smartphone accelerometer</h1>

<p align="center">
  <em>Is 10 seconds of motion enough to tell whether someone is above 0.08 g/dl?</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn 1.9" />
  <img src="https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white" alt="pandas 3.0" />
  <img src="https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license" />
</p>

---

**In short.** Can a phone's accelerometer tell, from 10 seconds of signal, that someone is above the 0.08 g/dl blood alcohol threshold? I built 56 features on 10 s windows, normalised them per participant, and compared four models, each evaluated on participants it had never seen, against a baseline that uses activity level alone. The best AUROC is 0.762; the selected SVM reaches a balanced accuracy of 70.9% but a precision of only 44.3%. That is too weak for any legal or social use; at most it is an indicative signal for mobile health.

## Context

Heavy drinking episodes expose people to immediate risks such as accidents and dangerous behaviour. "Just-in-time" mobile interventions need to detect intoxication as it happens, without any action from the user. A smartphone, carried all the time, offers a passive sensor for this: the accelerometer.

**Research question.** Can we detect, from 10 seconds of accelerometer signal, that a person is above the 0.08 g/dl blood alcohol threshold?

**Hypothesis.** Alcohol impairs motor coordination (balance, regularity of gait). This impairment should leave a trace in the signal, beyond the mere level of activity.

<p align="center">
  <img src="images/signal-sobre-ivre.png" alt="Ten seconds of signal from the same participant: regular oscillations at low TAC, jerky movements at high TAC" width="850" />
  <br />
  <sub>Same participant, same amplitude: regular movement at low TAC, jerky movement at high TAC.</sub>
</p>

## Dataset

- **13 participants** followed during a bar crawl (May 2017), with the ankle-bracelet TAC covering about 24 hours (the paper describes an 18-hour event; the phone accelerometer recorded only 2 to 16 hours per participant).
- **Phone accelerometer** (11 iPhones, 2 Android phones), nominally sampled at 40 Hz: 14 million measurements.
- **TAC** (*transdermal alcohol content*): SCRAM ankle bracelet, roughly one measurement every 30 minutes.
- **Target**: intoxicated if TAC ≥ 0.08 g/dl.

<p align="center">
  <img src="images/tac-participants.png" alt="TAC curves of the 13 participants over the bar crawl, with the 0.08 g/dl threshold" width="850" />
</p>

The reference paper, Killian et al. (2019), reaches 77.5% accuracy with a random forest.

## Approach

1. **Exploration**: quality, coverage and consistency of the two sources. It revealed a sensor failure, an identical alcohol file for two participants, and phones sampling between 22 and 50 Hz.
2. **Feature engineering**: cleaning, then segmentation into 26,306 labelled 10 s windows with 56 features (intensity, shape and regularity of the signal, context of the previous 5 minutes), normalised per participant.
3. **Modelling**: comparison of four models, each evaluated on a participant it has never seen, against a baseline based on activity alone.
4. **Hyperparameter tuning**, then error analysis.

## Results

| Model | AUROC | Balanced accuracy | Precision | Recall |
|---|---|---|---|---|
| **SVM (selected)** | **0.762** | **70.9%** | 44.3% | 86.2% |
| Random forest | 0.762 | 70.0% | 45.8% | 77.8% |
| Gradient boosting | 0.753 | 68.2% | 48.3% | 64.6% |
| Logistic regression | 0.662 | 67.0% | 45.3% | 67.2% |
| Baseline: activity only | 0.625 | 61.2% | 38.9% | 63.0% |

The SVM and the random forest tie on AUROC (0.762). I kept the SVM because it has a higher balanced accuracy (70.9% vs 70.0%) and a higher recall (86.2% vs 77.8%), at the cost of a slightly lower precision. With only 8 participants who alternate between sober and drunk, and no confidence intervals, the differences between the top models are not statistically established, so the SVM should not be read as clearly better than the random forest. Hyperparameters are tuned on the same participants as the evaluation, so these scores are slightly optimistic (see the methodological caveats below).

**Limits.** These overall results hide a major limitation: precision plateaus at 44%, which means more than one drunkenness alert in two is a false positive. The separation relies almost entirely on the user's overall activity level, and no model does better than this simple indicator at tracking a given person. As it stands, this performance is too fragile for a social or legal context such as a breathalyser check, where the cost of a false accusation is unacceptable. For mobile health applications, the tool could only serve as an indicative signal, combining several predictions over 1 to 2 minutes to stabilise the decision.

<p align="center">
  <img src="images/erreurs-svm.png" alt="True TAC of the windows misclassified by the SVM: false positives around 0.05 g/dl, false negatives around 0.13 g/dl" width="600" />
  <br />
  <sub>The errors are not limited to windows close to the threshold: many are clear-cut cases.</sub>
</p>

## Limitations and next steps

This lack of precision is largely explained by the quality and structure of the data. Of the 19 initial participants, only 12 had usable recordings, and only 8 actually alternated between sober and drunk during the follow-up. The position of the phone (pocket, bag, hand or table) and its orientation were unknown, which makes it impossible to relate the acceleration axes to a direction of travel.

Next steps:

- impose the same sensor on all subjects;
- isolate actual walking with the phone's native algorithms;
- adjust the decision threshold to the use case;
- collect more data, with a sober reference period for each individual;
- test MFCC coefficients, the main gain reported in the literature, under strict per-participant validation;
- apply convolutional or recurrent networks directly to the raw signal, provided there are many more participants.

**Two methodological caveats to keep in mind.**

- Per-participant normalisation uses the whole session of each participant, so it cannot be used as is in real time.
- Hyperparameters are tuned on the same participants as the evaluation, which makes the scores slightly optimistic. Nested cross-validation would be the proper fix.

## Running the notebook

The notebook and the text inside its figures are in French.

Requirements: Python 3.13 (the version used; recent versions of pandas require at least 3.11).

```bash
git clone https://github.com/bastaga15/ml-heavy-drinking-detection.git
cd ml-heavy-drinking-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Data.** The dataset (150 MB compressed, 660 MB uncompressed) is not included. Download `data.zip` from the UCI page [Bar Crawl: Detecting Heavy Drinking](https://archive.ics.uci.edu/dataset/515/bar+crawl+detecting+heavy+drinking), then unzip it into a `data/` folder at the repository root:

```
data/
  all_accelerometer_data_pids_13.csv
  phone_types.csv
  pids.txt
  clean_tac/
  raw_tac/
```

On Google Colab, the notebook reads the data from `MyDrive/data/` after mounting the Drive.

```bash
jupyter notebook BarCrawlDetectingHeavyDrinking.ipynb
```

Then "Restart & Run All". The SVM and random forest tuning grids are the slowest steps.

## 📚 References

- Killian, J. A., Passino, K. M., Nandi, A., Madden, D. R. and Clapp, J. (2019). *Learning to Detect Heavy Drinking Episodes Using Smartphone Accelerometer Data.* KDH workshop, IJCAI 2019. [PDF](http://ceur-ws.org/Vol-2429/paper6.pdf)
- Dataset: Killian, J., Madden, D. and Clapp, J. *Bar Crawl: Detecting Heavy Drinking*, UCI Machine Learning Repository, [doi:10.24432/C5TK6G](https://doi.org/10.24432/C5TK6G), CC BY 4.0 license.

## 📄 License

Code released under the MIT license (see `LICENSE`). The data belongs to its authors and is distributed by UCI under the CC BY 4.0 license.

---

<p align="center">
  Project carried out as part of the ISAE-SUPAERO curriculum by <strong>Bastien Lechat</strong>, <a href="https://lectech.fr">LecTech</a>
</p>
