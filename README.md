# ship-the-paper-gradient-masking

A small, dependency-free test of one idea from **[Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples](https://arxiv.org/abs/1802.00420)** (Anish Athalye, Nicholas Carlini and David Wagner, ICML 2018, arXiv:1802.00420).

Companion prototype for the *Ship the Paper* article **"Gradient masking makes a broken defence look robust. Five cheap checks catch most of it."**

## The research question

Athalye et al. examined the nine non-certified ICLR 2018 defences that claimed white-box robustness and found that **7 of 9 relied on obfuscated gradients**. Their attacks circumvented 6 completely and 1 partially, under each paper's own threat model. Section 3 of the paper lists five characteristic behaviours that give a masked gradient away, stated as things a careful reviewer should notice.

The paper proves the defences were broken. It does not tell you how well those five signs work as a gate you could put in front of a deployment decision. So:

> **If the five signs are run mechanically, as a pass or fail on every robustness claim, which broken defences do they catch and which do they let through?**

That question, and not the strength of any particular attack, is what a team choosing whether to trust a robustness number actually has to answer.

## What is in here

Four classifiers over the same synthetic task, attacked with the same budget, scored the same way.

| Classifier | What it does | Gradient type in the paper's taxonomy |
| --- | --- | --- |
| `undefended` | Nothing. Plain two-layer network | Honest |
| `quantized` | Rounds each pixel to one of 8 levels before classifying | Shattered, section 3 |
| `randomized` | Shifts the image by up to one pixel, redrawn every forward pass | Stochastic, section 3 |
| `adv-trained` | No preprocessing. Trained on worst-case points inside the ball | Honest |

`quantized` is input discretisation, the load-bearing part of thermometer encoding (Buckman et al. 2018). `randomized` is the same idea as random resizing and padding (Xie et al. 2018) reduced to a 6x6 grid. `adv-trained` is Madry et al. 2018. None of the three is a defence I invented, and all three were published with white-box robustness claims.

Six attacks, all bounded by the same L-infinity budget and all clipped to the pixel range:

| Attack | Gradient it uses | Source |
| --- | --- | --- |
| `fgsm` | One signed step | Goodfellow et al. 2015 |
| `pgd` | Random start plus 30 signed steps, projected back | Madry et al. 2018 |
| `bpda` | `pgd`, but the rounding step is the identity on the backward pass | Athalye et al. section 4.1 |
| `eot` | `pgd`, but each step averages the gradient over 8 draws of the shift | Athalye et al. section 4.2 |
| `random` | None. 200 uniform samples inside the ball | Athalye et al. section 3, sign 4 |
| `transfer` | Someone else's. PGD computed on the undefended model | Athalye et al. section 3, sign 2 |

And the five signs, in `src/diagnostics.py`, each written as a comparison between two numbers you already have:

1. one-step attacks beat iterative attacks
2. black-box transfer beats white-box attacks
3. an unbounded attack does not reach full success
4. random search beats gradient descent
5. a larger budget does not buy a stronger attack

## Results

120 evaluation points, epsilon = 0.20 in L-infinity, 30 PGD steps, Python 3.14.6 on an arm64 Mac. No network, no GPU, no model download. The full run takes about 70 seconds.

| Classifier | Clean | FGSM | PGD | Random | Transfer | Adaptive | Signs fired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `undefended` | 95.8% | 4.2% | 0.0% | 56.7% | 0.0% | n/a | 0/5 |
| `quantized` | 96.7% | 96.7% | **93.3%** | 58.3% | 17.5% | **5.0%** | **3/5** |
| `randomized` | 98.3% | 46.7% | 22.5% | 86.7% | 61.7% | 18.3% | 0/5 |
| `adv-trained` | 96.7% | 56.7% | 45.8% | 73.3% | 61.7% | n/a | 0/5 |

`quantized` reports **93.3% robust accuracy** against a textbook 30-step PGD attack. Its honest input gradient is exactly zero, so PGD's only movement is its own random start. Replace the backward pass through the rounding step with the identity, change nothing else, and the same model scores **5.0%**. That is an **88.3 point** gap produced by one line in the backward pass.

The three signs that fired on `quantized`:

| Sign | Expected | Observed |
| --- | --- | --- |
| Transfer beats white-box | transfer >= best white-box | 17.5% vs 93.3% |
| Unbounded attack falls short | 100% attack success | 55.8% |
| Random search beats gradients | random >= gradient | 58.3% vs 93.3% |

### The two signs that stayed quiet, and why it matters

**Sign 1, one-step beats iterative, did not fire.** FGSM scored 96.7% and PGD 93.3%, so the iterative attack was nominally the stronger of the two and the ordering looked correct. Both numbers are fiction: neither attack has a usable gradient, and the 3.4 point difference is PGD's random start. The most quoted sign in the list was silent on the one defence in this repository that is completely broken.

**Sign 5, a larger budget does not help, did not fire either, and only just.** The sweep gains 53.4 points of attack success between epsilon = 0.05 and epsilon = 1.00, against the 50 point threshold in `src/diagnostics.py`. That threshold is mine, not the paper's. Move it four points and the count becomes 4 of 5.

The count is therefore sensitive to a constant I chose. The verdict is not, because three signs fired independently. If you take one thing from this repository into a build gate, take that distinction.

### Stability across five model seeds

`python3 eval.py --seeds 5`

| Classifier | PGD | Adaptive drop | Signs fired |
| --- | ---: | ---: | ---: |
| `undefended` | 0.0% to 4.2% | n/a | 0/5 every run |
| `quantized` | 91.7% to 96.7% | **+84.2 to +90.8 pts** | 3 to 4 of 5 |
| `randomized` | 20.0% to 24.2% | **-0.8 to +6.7 pts** | 0/5 every run |
| `adv-trained` | 45.0% to 50.8% | n/a | 0/5 every run |

The BPDA result on `quantized` is not seed luck. The EOT result on `randomized` is not a result at all: the drop crosses zero, so at this scale the prototype cannot say that averaging the gradient over eight draws of the shift beats a single draw.

That leaves the `randomized` row genuinely unresolved. Every one of the five signs stayed quiet on it in every run, and my adaptive attack could not show that they were wrong to. Either the defence is honest at this scale, or my attack is too weak to prove otherwise, and this prototype does not distinguish those two cases.

### Capacity probe

The same adversarial training recipe at three hidden widths, everything else fixed. Chance on this task is 25.0%.

| Hidden | Clean | FGSM | PGD | Random | Signs fired |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 28.3% | 29.2% | 29.2% | 28.3% | 2/5 |
| 20 | 35.0% | 26.7% | 26.7% | 11.7% | 3/5 |
| 48 | 95.0% | 51.7% | 44.2% | 72.5% | 0/5 |

At width 12 the network is too small to fit the robust objective and settles near a constant classifier. Madry et al. report exactly this dependence on capacity in their Figure 4, and I did not go looking for it: the first version of this prototype used 20 hidden units and produced a 24.2% "robust" model that I spent an hour blaming on my attack code.

Note the shape of the failure. It does not raise an error. It reports a robust accuracy, and 29.2% at width 12 is *higher* than that model's 28.3% clean accuracy, which cannot happen to a deterministic classifier under an attack that is genuinely searching. Two signs caught it, so the gate works here, but it caught it for reasons unrelated to gradient masking.

## Running it

```bash
python3 eval.py                 # full run, writes results.json
python3 eval.py --quick         # 40 evaluation points, a few seconds
python3 eval.py --seeds 5       # repeat across seeds, writes stability.json
python3 -m unittest discover -s tests -t .
```

No arguments, no configuration file, no download. Python 3.9 or newer.

## What this does not do

- It is not a reproduction of the paper. There is no CIFAR-10, no ImageNet, no wide ResNet, no InceptionV3, and none of the nine ICLR 2018 defences in their published form.
- The task is synthetic and easy. A plain network reaches 95.8% on it. Nothing here says how the five signs behave on a real model with a real defence.
- Two of the paper's three attack techniques are implemented. Reparameterisation, section 4.3, is not, because nothing here has an optimisation loop in the forward pass for it to attack.
- The `randomized` result is inconclusive, as above. It is reported because leaving it out would make the gate look better than it is.
- Nothing here evaluates a certified or provable defence, and those have different failure modes.

## Layout

```
data/glyphs.py      synthetic 6x6 four-class image set, fixed seed
src/model.py        two-layer ReLU network, hand-written gradients
src/defenses.py     the four classifiers, and what each one lets the attacker differentiate
src/attacks.py      fgsm, pgd, bpda, eot, random search, transfer
src/diagnostics.py  the five signs of section 3, as a pass or fail
eval.py             runs everything, writes results.json and stability.json
tests/              33 tests, including finite-difference checks on every gradient path
```

The gradient tests are the ones worth reading. Every number above depends on the input gradient being correct, and a wrong gradient would have made the undefended model look robust and turned this repository into a study of my own bug. `tests/test_model.py` and `tests/test_defenses.py` check both gradient paths against central finite differences.

## Citation

```bibtex
@inproceedings{athalye2018obfuscated,
  title     = {Obfuscated Gradients Give a False Sense of Security:
               Circumventing Defenses to Adversarial Examples},
  author    = {Athalye, Anish and Carlini, Nicholas and Wagner, David},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning},
  year      = {2018},
  url       = {https://arxiv.org/abs/1802.00420}
}
```

The authors released their own re-implementations and attacks at
[github.com/anishathalye/obfuscated-gradients](https://github.com/anishathalye/obfuscated-gradients).
That repository, not this one, is the reference implementation.

## License

MIT. See [LICENSE](LICENSE).
