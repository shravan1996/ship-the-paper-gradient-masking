"""A deterministic synthetic image set, small enough to attack in pure Python.

Four classes on a 6x6 grid. Each class is a stroke pattern placed at a random offset with a
random intensity, plus uniform pixel noise. Pixels live in [0, 1], which is the space the
attacks and the epsilon budget are defined over, exactly as in Athalye et al. section 2.2.

The set is generated from a fixed seed, so every run of eval.py sees the same data.
"""

import random

GRID = 6
DIM = GRID * GRID
CLASSES = 4
CLASS_NAMES = ("vertical", "horizontal", "diagonal", "corner")


def _blank():
    return [0.0] * DIM


def _at(pixels, row, col, value):
    if 0 <= row < GRID and 0 <= col < GRID:
        pixels[row * GRID + col] = value


def _stroke(label, rng):
    """Draw one class pattern at a random offset with a random intensity."""
    pixels = _blank()
    value = rng.uniform(0.65, 1.0)

    if label == 0:  # vertical bar
        col = rng.randrange(1, GRID - 1)
        for row in range(GRID):
            _at(pixels, row, col, value)
    elif label == 1:  # horizontal bar
        row = rng.randrange(1, GRID - 1)
        for col in range(GRID):
            _at(pixels, row, col, value)
    elif label == 2:  # diagonal
        shift = rng.randrange(-1, 2)
        for step in range(GRID):
            _at(pixels, step, step + shift, value)
    else:  # corner
        row = rng.randrange(0, GRID - 2)
        col = rng.randrange(0, GRID - 2)
        for step in range(3):
            _at(pixels, row + step, col, value)
            _at(pixels, row + 2, col + step, value)

    return pixels


def _noisy(pixels, rng, noise):
    out = []
    for value in pixels:
        shifted = value + rng.uniform(-noise, noise)
        out.append(0.0 if shifted < 0.0 else 1.0 if shifted > 1.0 else shifted)
    return out


def dataset(count, seed, noise=0.48):
    # 0.48 is chosen so a plain network lands in the mid-nineties rather than at 100%. A saturated
    # clean accuracy would hide both the accuracy cost of adversarial training and any effect a
    # defence has on ordinary inputs, and those are two of the things worth seeing.
    """Return (inputs, labels) with classes in round-robin order, then shuffled."""
    rng = random.Random(seed)
    inputs, labels = [], []
    for index in range(count):
        label = index % CLASSES
        inputs.append(_noisy(_stroke(label, rng), rng, noise))
        labels.append(label)

    order = list(range(count))
    rng.shuffle(order)
    return [inputs[i] for i in order], [labels[i] for i in order]


def splits(train=480, test=240, seed=20260812):
    """Train and test sets drawn from the same generator with disjoint seeds."""
    train_x, train_y = dataset(train, seed)
    test_x, test_y = dataset(test, seed + 1)
    return (train_x, train_y), (test_x, test_y)
