# Stellar Classifier

Is that dot in the sky a star, a galaxy, or a quasar (the blazing core of a far-off
galaxy)? A telescope measures how bright it looks through five colour filters, and
this project trains a model that guesses the answer from those five numbers. The
interesting part is not the guess. It is when the guess can be trusted.

![Three accuracies as bars. On a random split the model gets 87 percent right. Trained on the brighter half of the catalogue and tested on the fainter half it gets 53 percent; the other way round, 52 percent. A dashed mark on each bar shows the 59 or 60 percent you score by always answering "galaxy", and both shifted bars fall short of it.](docs/shift.png)

**Asked about objects like the ones it learned from, it is right 87% of the time.
Asked about fainter ones, 53%.** Six in ten of these objects are galaxies, so
whoever always says "galaxy" is right 59% of the time without looking. On the
fainter objects the model does worse than that. And the faint ones are the ones worth
asking about: the right answer comes from an object's spectrum, and that takes far
more light than a photo through a filter.

Then I went looking for why. How bright something looks depends on how far away it
is. The differences between the five numbers, which astronomers call colours, depend on
that much less for most objects. Given the differences, the same model gets 66% instead
of 53%. The other way round, when it learns from the fainter half and is asked about the
brighter one, it gets 76% instead of 52%. That wins back 38% and 68% of what was lost,
and nothing new was measured. Part of the failure was the form in which I handed the
model its numbers.

Nothing here is new to astronomy. It is a careful version of a standard
exercise: I took a one-notebook class project, rebuilt it so every result can
be re-run, and then went looking for ways to break it.

## Try it

```bash
pip install -r requirements.txt
# put star_classification.csv in data/ (17 MB, see "The data" below)
python tools/check_data.py   # is this the file the numbers below come from?

python run.py 05             # the shift on its own, 1 minute
python run.py 06             # the colours on its own, 4 minutes
python run.py all            # all six, 20 minutes
```

Those times are from the run that the results on this page come from, on a shared
2-core machine. `python tools/make_figure.py` redraws both pictures on this page from
the results of your own run.

## The data

100,000 objects from a Sloan Digital Sky Survey DR17 catalogue. Each one has
magnitudes in five bands (`u`, `g`, `r`, `i`, `z`), a spectroscopic class, and a
redshift. The classes are uneven: 59.4% galaxies, 21.6% stars, 19.0% quasars.
Exactly one row carries the SDSS `-9999` "no valid measurement" sentinel in a
band; `src/data_loader.py` drops it, which leaves 99,999 objects.

The CSV is not in the repo, and git ignores it. It is the file of the Kaggle
"Stellar Classification Dataset - SDSS17" by fedesoriano, which needs a free
account; copies of the same file are mirrored elsewhere, and the catalogue behind
it is public SDSS data ([Abdurro'uf et al. 2022, ApJS 259, 35](https://doi.org/10.3847/1538-4365/ac4414)). Whatever copy you get, `python tools/check_data.py` tells you
whether it is the one every number here was measured on: 16,655,862 bytes, MD5
`92a559f93cda6ddcd893ffb977a2ee6d`, 100,000 rows, 59445 galaxies, 21594 stars,
18961 quasars. A different copy still runs, but its numbers will differ: with the same
rows in another order, other objects land in the test part, and that already moves
the forest by a few tenths of a point.

Three choices worth naming:

- **Redshift is not a feature.** It comes from spectroscopy, the same
  observation that produced the labels, and it tracks the class almost
  directly. Handing it to the model is close to handing it the answer, so the
  default feature set is the five bands only. Experiment 02 measures what
  happens if you ignore that.
- **Macro-F1 next to accuracy.** With 59% galaxies, accuracy flatters a model that
  is weak on the two rarer classes. Macro-F1 weights the three classes equally and
  shows that weakness. The tables of 03 and 06 show accuracy alone; for 06 the
  macro-F1 is in `findings.md`.
- **The always-galaxy rule beside every score of 05 and 06.** Whoever always says
  "galaxy" is right 59 or 60 times in a hundred, so only what is above that was earned.

## The six experiments

| | Question | Headline |
|---|---|---|
| 01 | How do four standard models compare on the same split? | Random forest 87.42%, k-NN 86.25%, gradient boosting 81.75%, logistic regression 75.75% |
| 02 | How much does redshift inflate the score? | 87.4% to 98.0%, with redshift taking 66% of the forest's feature importance |
| 03 | How fast does each model fall apart under measurement noise? | The best clean model degrades fastest |
| 04 | Which bands carry the signal? | Dropping `u` costs the most (2.4 points); the importance ranking is stable across seeds |
| 05 | What if the test objects are not like the training objects? | 87% falls to 53% and 52%, below the always-galaxy baseline |
| 06 | Is that the model or the features? | Colours instead of raw magnitudes: 66% and 76%, above the baseline again |

### 01, model comparison

Same split, same metrics, four models.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Fit time |
|---|---|---|---|---|
| Random forest | 0.8742 | 0.8390 | 0.8726 | 52 s |
| k-nearest neighbours | 0.8625 | 0.8244 | 0.8607 | 0.4 s |
| Gradient boosting | 0.8175 | 0.7598 | 0.8098 | 106 s |
| Logistic regression | 0.7575 | 0.6702 | 0.7366 | 1.0 s |

Per class, the forest gets F1 0.926 on galaxies, 0.806 on quasars, 0.785 on stars.
Fit times are from one run on a busy 2-core machine. They move with hardware
and say nothing about how good a model is.

The linear model trailing by 12 points says the classes are not separable by
straight boundaries. k-NN coming within 1.2 points of the forest, and fitting
in under a second against the forest's 52, suggests the forest is not finding
much structure beyond what the five nearest objects already show.

### 02, feature leakage

| Feature set | Accuracy | Macro-F1 |
|---|---|---|
| Five bands | 0.8742 | 0.8390 |
| Five bands plus redshift | 0.9795 | 0.9761 |

Redshift alone takes 0.66 of the forest's feature importance, more than the five
bands together. A 98% built that way does not survive contact with an object
that has no spectrum, which is the whole population a photometric classifier is
for.

### 03, noise

Each model is trained once on clean data, then scored on test features with
Gaussian noise added. Noise is measured in multiples of each feature's own
standard deviation, so one level means the same thing for every band. Every
model is scored on the identical noisy rows at a given level. Accuracy in percent:

| Noise (x std) | Logistic reg. | Random forest | Gradient boosting | k-NN |
|---|---|---|---|---|
| 0.0 | 75.75 | 87.42 | 81.75 | 86.25 |
| 0.1 | 73.46 | 77.09 | 80.31 | 77.88 |
| 0.25 | 67.59 | 59.41 | 70.75 | 64.37 |
| 0.5 | 58.31 | 43.33 | 54.26 | 49.40 |
| 1.0 | 49.76 | 35.68 | 39.18 | 40.39 |
| 2.0 | 43.52 | 34.41 | 31.21 | 39.99 |

The ranking inverts. The random forest wins on clean data and is last of the
four by a quarter of a standard deviation of noise, and it stays at the bottom
until the heaviest level, where gradient boosting drops below it. Logistic
regression, the worst model on clean data, is the best of the four at every
level from 0.5 on, though by then all four score less than the 59.45 that always
answering "galaxy" gets. A clean benchmark table cannot tell you this.

### 04, which bands matter

Drop one band, retrain, measure the cost: `u` 2.44 points, `r` 1.74, `g` 1.41,
`z` 1.30, `i` 0.79. Retrained under five seeds, the forest's importance ranking
does not move (`z` first every time, standard deviations of 0.0064 or less).

The two measures disagree, and that is the useful part. Gini importance puts
`z` first; the ablation puts `u` first. The reading I would defend is that a
feature can be used in many splits and still be replaceable by the others,
which is what `z` looks like here, while `u` carries something the other four
do not cover. Built-in importance and ablation answer different questions, so
one of them alone is a weak basis for "this band matters most".

### 05, dataset shift

Split the catalogue at the median `r` magnitude (20.125) into a bright half and
a faint half, train on one, test on the other.

| | Accuracy | Macro-F1 | Always galaxy |
|---|---|---|---|
| Random split, same training size | 87.21 | 83.62 | 59.45 |
| Bright to faint | 53.34 | 44.84 | 58.91 |
| Faint to bright | 51.59 | 45.76 | 59.98 |

The two directions land 33.9 and 35.6 points below the random split, and below
the always-galaxy baseline for their test half. The galaxy share barely moves
between the halves (0.600 and 0.589), so this is not just the majority class
shifting. What inverts is the rest: quasars go from 11% of the bright half to
27% of the faint half, stars from 29% down to 14%.

### 06, colours instead of magnitudes

A magnitude says how bright an object looks, which mixes what it is with how
far away it is. A colour is one magnitude minus the next (`u-g`, `g-r`, `r-i`,
`i-z`), so most of the brightness cancels and what is left is the shape of the
spectrum. The two halves in experiment 05 were cut by brightness, so this is the
obvious thing to try.

![Six accuracies as bars, two per split. On a random split raw magnitudes get 87 percent and colours 86. From the bright half to the faint half, magnitudes get 53 percent and colours 66. From the faint half to the bright half, magnitudes get 52 percent and colours 76. A dashed mark shows what always answering "galaxy" gets, 59 or 60 percent: only the two magnitude bars under shift fall short of it.](docs/colours.png)

| Features | Random split | Bright to faint | Faint to bright |
|---|---|---|---|
| 5 magnitudes | 87.15 | 53.34 | 51.59 |
| 4 colours | 86.42 | 66.13 | 75.84 |
| 4 colours + `r` | 88.61 | 69.99 | 68.75 |
| always galaxy | 59.45 | 58.91 | 59.98 |

The 87.15 in the first row is the same thing as the 87.21 in experiment 05, on
the same rows. The two hand them to the forest in a different order and the
bootstrap draws accordingly, which is worth 0.06 of a point. `findings.md` has
the long version.

Three things come out of this, and only the first one is the one I went in for.

**The shift is survivable.** Colours alone turn a 53 into a 66 and a 52 into a
76, from below the always-galaxy rule to clearly above it. The model is the same
forest with the same settings; nothing was tuned.

**It is a trade, not a free win.** On a random split colours are slightly worse
than raw magnitudes (86.42 against 87.15). How bright an object looks does carry
real signal when the test objects look like the training ones. Keeping one magnitude
alongside the colours is the best of the three on a random split (88.61) and the
best under bright-to-faint (69.99), but it is the worse of the two colour sets
in the other direction (68.75 against 75.84). I can't say why it helps one way and
hurts the other: in both, `r` lies outside everything the model was trained on.

**The colours carry no new measurements.** `u-g` is a subtraction of two
numbers the model already had, and colours plus `r` are the five magnitudes in
different coordinates, so nothing was added. To check that, the same comparison
runs through logistic regression, where that change of coordinates is almost a
no-op: it moves by 0.16 points at most (66.40 to 66.24 under bright-to-faint, where
the forest gains 16.65). So the gain is not information. My reading is that a
forest splits one feature at a time, so a boundary like "`u-g` above 1.2" takes a
staircase of cuts in magnitude space and one cut in colour space.

That also limits what this experiment shows. It is about the forest. The logistic
regression beats the always-galaxy rule from bright to faint on the raw magnitudes
already, and from faint to bright it gets 39.8% with either set, the worst score
on this page for a shift.

## What this does not show

- One survey, one catalogue. Nothing here says how the model travels to another
  instrument.
- The brightness split moves the feature distribution and the class mix at the
  same time, so I cannot say how much of the fall is which. The class
  shares above are there so you can judge it.
- Colours win back part of what the shift cost, not all of it. 66% and 76% are well
  under the 87% a random split reports, and I did not test whether they hold up under
  a shift that is not about brightness.
- The noise is Gaussian and injected by me. Real photometric error is not that
  tidy.
- Spectroscopic labels are taken as truth.
- Classical models only, with scikit-learn's default settings and no tuning (the
  logistic regression may take more steps than the default). A tuned model
  would score higher on the clean split; whether it would hold up better under
  shift is not something I tested.

## Layout

```
run.py                 experiment runner (experiment files start with a digit,
                       so they are run by path, not imported)
src/data_loader.py     load, drop sentinels, select features, the split of 01 to 04
src/models.py          the four models
src/evaluate.py        metrics, confusion matrices, figures
experiments/01..06     one file per experiment, writes into results/
tools/check_data.py    is the CSV in data/ the one the numbers come from?
tools/make_figure.py   redraws the two README pictures from results/
tests/                 pytest suite, runs without the dataset
notebooks/             the class notebook this grew out of, left as it was
findings.md            the long write-up, with every table
docs/                  the two pictures above
```

`results/` is produced by a run and is gitignored.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests use small frames built in the test file, so they need no download and
finish in seconds. They cover the parts where a silent mistake would spoil every
number downstream: the sentinel rows really being dropped, redshift staying out
of the default feature set, the split of 01 to 04 being identical and stratified
every time it is taken, accuracy and macro-F1 pulling apart on imbalanced input, the
confusion matrix not being transposed, the noise being scaled by each feature's
own spread and drawn once so every model meets the same rows, the colours being
the differences they claim to be, and for 05 and 06 that the model trains on one
half of the brightness and is tested on the other, that the random split next to it
is as large and keeps the class shares, and that every score is compared against the
baseline of its own test half. GitHub runs them on every push to `main`
and on every pull request (`.github/workflows/check.yml`).

## Where it came from

`notebooks/Machine_Learning_Project.ipynb` is the original: load, fit a random
forest, print 87.38%, save the model. The 87.42% on this page is the same model
on the same seed after the one sentinel row is dropped. That one row is enough to
change which objects are drawn: 408 of the 20,000 test objects are different ones.
I ran it both ways to be sure that is the whole difference between the two numbers.

The notebook already had a first look at the importances, at redshift and at
noise. The six experiments do those again with fixed seeds and add the rest, and
the structure under `src/` exists so that all of them see the same data.

Reproduced on 31 December 2026 with Python 3.12.3, scikit-learn 1.10.0,
pandas 3.1.2 and numpy 2.6.0. Every result on this page and in `findings.md`
comes from that run, except for what was measured on its own: the notebook's 87.38%,
the 408 objects, the forest on the same rows in another order, and the one score of
the first write-up that `findings.md` still quotes.
