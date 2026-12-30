from math import exp
from random import Random


def sigmoid(x):
    return 1 / (1 + exp(-x))


def sample(seed, n):
    rng = Random(seed)
    for _ in range(n):
        debt, income = rng.gauss(0, 1), rng.gauss(0, 1)
        risk = sigmoid(-3 + 1.2*debt - .7*income)
        yield (1., debt, income), int(rng.random() < risk)


def predict(x, weights):
    return sigmoid(sum(a*b for a, b in zip(x, weights)))


def fit(rows):
    weights = [0.] * 3
    for _ in range(150):
        grad = [0.] * 3
        for x, y in rows:
            error = predict(x, weights) - y
            for i, feature in enumerate(x):
                grad[i] += feature * error
        weights = [w - .8*g/len(rows) for w, g in zip(weights, grad)]
    return weights


def evaluate(scores, cutoff):
    missed = sum(p < cutoff and y == 1 for p, y in scores)
    alarms = sum(p >= cutoff and y == 0 for p, y in scores)
    return 8*missed + alarms, missed, alarms


if __name__ == "__main__":
    assert evaluate([(.1, 1), (.9, 0)], .5) == (9, 1, 1)
    model = fit(list(sample(1, 3000)))
    validation = [(predict(x, model), y) for x, y in sample(2, 1000)]
    best = min((i/100 for i in range(101)), key=lambda t: evaluate(validation, t)[0])
    test = [(predict(x, model), y) for x, y in sample(3, 1000)]
    for t in (.5, best):
        cost, fn, fp = evaluate(test, t)
        print(f"Cutoff {t:.2f} | cost {cost} | missed {fn} | false alarms {fp}")
