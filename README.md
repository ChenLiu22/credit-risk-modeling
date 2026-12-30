# What changes when a missed default costs more?

**Python · Synthetic demonstration**  |  [Portfolio](https://github.com/ChenLiu22)

Fit logistic regression by gradient descent on 3,000 simulated applicants. Select a threshold on 1,000 validation cases and compare with 0.5 on 1,000 unseen cases. A missed default costs eight units and a false alarm costs one. The simulated features represent standardized leverage and income.

## Run locally

Python 3.10+ with the standard library. No downloads or credentials are required after cloning.

```bash
python3 demo.py
```

## Example output

```text
Cutoff 0.50 | cost 653 | missed 81 | false alarms 5
Cutoff 0.12 | cost 401 | missed 25 | false alarms 201
```

The lower threshold reduces missed defaults but raises false alarms. Changing the assumed cost ratio changes the preferred operating point.

## Scope

This AI-assisted portfolio example uses synthetic inputs and includes sanity checks. It contains no employer code, competition data or original coursework.
