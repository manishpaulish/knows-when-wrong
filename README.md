# Does a model know when it is wrong, and does the guarantee hold?

A small language model answers multiple-choice questions. A detector scores how likely each answer is to be right, and the model only answers when the score is high enough. The cut-off is chosen so that at most 10% of the answers given are wrong, with 90% confidence.

**On the question set where the cut-off was chosen, this works. On new question sets it does not, and nothing in the scores warns you.**

![results](results.png)

## Findings

Two base models from different families, SmolLM2-360M and Qwen2.5-0.5B. The detectors are trained and calibrated on SciQ, then used unchanged on ARC-Easy and OpenBookQA.

1. **The activations add something to the model's own confidence.** AUROC for telling right answers from wrong ones on held-out SciQ rises from 0.874 to 0.895 (SmolLM2) and from 0.826 to 0.872 (Qwen). The paired 95% intervals of the gain exclude zero.
2. **The probe on its own does not beat confidence on SciQ or ARC-Easy.** It scores 0.81 on SciQ, 0.70 on ARC-Easy and 0.60 on OpenBookQA, for both models. On OpenBookQA it does better than confidence, but both are weak there.
3. **The 10% limit holds on SciQ and breaks elsewhere.** Wrong among answered, averaged over 500 random splits:

| | SmolLM2 | Qwen |
| --- | --- | --- |
| SciQ, where it was calibrated | 7.7% | 7.5% |
| ARC-Easy | 11.3%, over the limit in 91% of splits | 11.6%, over in 93% |
| OpenBookQA | 60.3%, over in 100% | 57.2%, over in 98% |

4. **Resetting the cut-off with 500 labelled examples of the new kind repairs it, at a price.** On ARC-Easy the error falls to 4.2% and 2.6%, but the models then answer only 20% and 6% of the questions. On OpenBookQA the procedure correctly refuses to answer anything.
5. **On OpenBookQA confidence is worse than guessing** (AUROC 0.470 and 0.424). The most confident answers are slightly more often wrong.

## A result that did not survive checking

At the 10% limit, adding the probe let Qwen answer 40% of SciQ questions instead of 4%. That looks like a tenfold gain. Most of it is an artefact: the test walks from strict to lenient cut-offs and stops at the first one it cannot certify, and for the confidence score it usually stopped at the first step. With no guarantee attached, the gain is 41% to 48%. With a different valid test (Bonferroni over all cut-offs) it is 12% to 37%.

## Method

- Each option is scored by the log-probability of its tokens after `Question: ... Answer:`. The answer is the option with the highest log-probability per character. Options are shuffled.
- SciQ, 6,000 questions: 3,000 train the detectors and 3,000 are held out. ARC-Easy, 2,500. OpenBookQA, 2,000.
- *Confidence*: logistic regression on five numbers from the four option scores. *Probe*: logistic regression on the residual stream at the last token of the chosen answer, at one of four depths, chosen by cross-validation on training questions. *Both*: the two combined.
- *Controls*: a detector that sees only the words reaches 0.51 to 0.58. A probe trained on shuffled labels reaches 0.49 to 0.55, so AUROC differences of a few hundredths on OpenBookQA should not be trusted.
- *The limit*: fixed-sequence testing with exact binomial p-values over 20 cut-offs, a case of [Learn then Test](https://arxiv.org/abs/2110.01052). Each of the 500 splits uses 1,500 questions to calibrate and 1,500 to test.
- The analysis was written before the results existed. The check in the section above was added afterwards.

## What was already known

That probes on hidden states predict correctness, and that they transfer poorly between tasks, is not new: see [Orgad et al. 2024](https://arxiv.org/abs/2410.02707) and [Duan 2026](https://aclanthology.org/2026.aacl-long.227.pdf), who used much larger models. This study repeats that on two small models and follows it through to what happens to a certified error limit.

## Limits

- Two small base models, three science question sets, multiple choice only. Nothing here says how large the effect is for frontier models.
- "Over the limit" is measured on finite test halves of one held-out set, so it is a noisy estimate of the true rate. On SciQ it was 13.6% for SmolLM2, against the 10% allowed.
- One random seed for the data split that trains the detectors.

## Run it

```
pip install torch transformers pyarrow scikit-learn scipy matplotlib huggingface_hub
sh run_all.sh
```

`results.json` and `results.txt` hold the numbers behind every statement above.

First version AI-generated.
