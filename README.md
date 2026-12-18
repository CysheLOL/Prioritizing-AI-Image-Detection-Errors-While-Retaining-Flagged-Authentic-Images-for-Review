# Prioritizing AI Image Detection Errors While Retaining Flagged Authentic Images for Review

Six detectors can flag the same image. Reviewing several verdicts on that image may uncover several errors, but it still reaches only one source. We compare three ways of assigning the remaining review slots after protecting every synthetic verdict referred by a disagreement rule.

## Results

With review slots for 20% of each detector’s stable decisions, greedy ranking reached 1,373 more CIFAKE images with errors than independent ranking. It found 114 fewer errors. On Tiny-GenImage, it reached 103 more images and found nine more errors.

| Dataset | Allocation | Errors found | Images with errors | Images opened |
| --- | --- | ---: | ---: | ---: |
| CIFAKE | Independent | 16,578 | 10,923 | 14,837 |
| CIFAKE | Greedy | 16,464 | 12,296 | 16,704 |
| CIFAKE | Minimum-cost flow | 16,485 | 12,216 | 16,672 |
| Tiny-GenImage | Independent | 1,831 | 1,278 | 2,170 |
| Tiny-GenImage | Greedy | 1,840 | 1,381 | 2,349 |
| Tiny-GenImage | Minimum-cost flow | 1,845 | 1,382 | 2,349 |

All three methods retained the same mandatory referrals. These included 4,518 of the 5,450 authentic CIFAKE images flagged by at least one detector and 672 of 2,213 in Tiny-GenImage. At least four detectors agreed on a false flag for 510 authentic CIFAKE images and 599 authentic Tiny-GenImage images. The disagreement rule referred none of those false flags.

## Analysis

Use Python 3.11. Run the commands from the repository root. Each program writes CSV to standard output.

```sh
python -m pip install -r requirements.txt
python src/selection.py
python src/costs.py
python src/bootstrap.py --workers 4
```

| Results | Interpretation |
| --- | --- |
| [Selection](results/selection.csv) | D ranks by disagreement. PA ranks by the estimated probability of synthesis. PD subtracts 0.05 per prior selection of the same image. Flow maximizes the corresponding score under detector quotas. |
| [Review costs](results/costs.csv) | Each decision costs one unit. Opening a distinct image incurs an extra charge. The full PA queue sets the budget. The means use 100 paired orders. At an opening cost of one, PT uses sign scores, PB blends scores with votes, PC prioritizes vote counts, and PRD permits both verdict directions. |
| [Paired intervals](results/intervals.csv) | Each of 2,000 draws per dataset resamples images with replacement, keeps their six verdicts together and rebuilds the queues. Differences are method minus reference. |

Run `python src/selection.py --sweep` for the quota and penalty comparisons. Run `python src/costs.py --shuffle` for the control that permutes assignments among images with identical verdicts and mandatory referrals.

## Data

The input files contain frozen predictions for [38,937 CIFAKE images](data/cifake.npz) and [7,000 Tiny-GenImage images](data/tiny_genimage.npz). Each row represents one source. The six columns of `verdict`, `stable` and `tie` correspond to detectors. The vectors `score` and `sign_score` contain the two fusion scores. The binary reference label `synthetic` is used to measure errors after selection.

The Python implementation covers allocation and statistical analysis using stored scores. The reported allocation times refer to the original C++17 greedy queue and OR-Tools solver. Review costs are simulated. Both evaluation sets had been examined previously.

- [CIFAKE](https://doi.org/10.1109/ACCESS.2024.3356122) by Bird and Lotfi. [Input revision](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset/tree/6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31).
- [GenImage](https://arxiv.org/abs/2306.08571) by Zhu et al. [Tiny-GenImage validation split](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage/tree/89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69) by TheKernel01. The study resized images to 32 by 32 pixels and evaluated eight views per source. The derived Tiny-GenImage data are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) where applicable.
