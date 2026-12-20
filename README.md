# Chinese Idiom Cloze with BERT (基于BERT的中文成语完形填空)

Fills in missing Chinese idioms (成语) in Chinese text passages. Each blank comes with 10 candidate idioms, and the model has to pick the right one. This repo fine-tunes Chinese BERT-style encoders on the [ChID](https://github.com/chujiezheng/ChID-Dataset) dataset in two ways, multiple-choice scoring with `[CLS]` and MLM cloze scoring, and compares them. The best model, RoBERTa-wwm-ext with multiple-choice scoring, gets **73.25%** on the test set and **66.95%** on the harder out-of-domain set.

Individual lab for the Deep Learning course (深度学习, Lab 5) at Beijing Institute of Technology, spring 2026.

![Accuracy](assets/fig3_acc.png)

## Data

The ChID competition version, as provided for the course. Each passage can have several blanks, marked `#idiom######`, and the 10 candidates are shared by all blanks in the passage. Every blank becomes one training or test sample.

| Split | Blanks | Used for |
|---|---|---|
| train | 577,157 | training (the first 100,000 were used) |
| dev | 23,011 | model selection (the first 5,000 were used) |
| test | 23,209 | in-domain test |
| out | 27,704 | out-of-domain test (harder) |

## Methods

![Multiple-choice model](assets/fig1_arch.png)

**Multiple-choice `[CLS]` scoring** (`dataset.py`, `model.py`), the main method. For each candidate, the blank is replaced by that idiom and any other blanks in the same passage by `[UNK]`. The text around the blank is cut to fit 128 tokens, keeping about the same amount on each side, giving `[CLS] left context + candidate + right context [SEP]`. The encoder's `[CLS]` vector goes through dropout (0.1) and a linear layer to one score. The 10 scores are trained with cross-entropy against the correct index.

**MLM cloze scoring** (`mlm_dataset.py`, `mlm_model.py`), the comparison. The blank becomes four `[MASK]` tokens, one per character. The code assumes four-character idioms (`IDIOM_LEN = 4`) and cuts or pads any other candidate to four characters. A candidate's score is the sum of the log-probabilities of its four characters at those positions. Training uses the masked-LM loss on the correct idiom's characters.

**Training** (`train.py`, `train_mlm.py`): 2 epochs on the first 100,000 training blanks (17% of the training set), fp16 mixed precision, AdamW with weight decay 0.01, a linear schedule with 5% warmup, maximum length 128, seed 42. After each epoch the model is scored on the first 5,000 dev blanks, and the best checkpoint is kept.

| Run | Encoder | Learning rate | Batch × gradient accumulation | Training time |
|---|---|---|---|---|
| Multiple-choice | `hfl/chinese-roberta-wwm-ext` | 2e-5 | 8 × 2 | 2 h 03 min |
| Multiple-choice | `hfl/chinese-macbert-base` | 2e-5 | 8 × 2 | 2 h 06 min |
| MLM cloze | `hfl/chinese-roberta-wwm-ext` | 3e-5 | 16 × 1 | 35 min |

All three were trained on one RTX 4070 Laptop GPU (8 GB).

## Results

| Model | Method | dev (first 5,000) | test | out |
|---|---|---|---|---|
| RoBERTa-wwm-ext | multiple-choice | 73.36% | **73.25%** (17,001 / 23,209) | **66.95%** (18,547 / 27,704) |
| MacBERT-base | multiple-choice | 72.80% | 73.01% (16,946 / 23,209) | 66.90% (18,534 / 27,704) |
| RoBERTa-wwm-ext | MLM cloze | 68.28% | 68.19% (15,827 / 23,209) | 60.12% (16,655 / 27,704) |

All three were best after epoch 2. After epoch 1 the dev scores were 71.10%, 70.56% and 63.90%.

- **The scoring method matters more than the encoder.** With the same encoder and data, multiple-choice scoring beats MLM cloze scoring by 5.1 points on test and 6.8 points on out. A likely reason: multiple-choice scores the whole idiom in its context, while MLM adds up four separately predicted characters. RoBERTa-wwm-ext and MacBERT-base are within 0.3 points of each other.
- **The out-of-domain set is harder:** accuracy drops by about 6 points for the two multiple-choice models and 8 points for MLM.
- **Dev predicts test well.** The dev score, measured on a 5,000-blank subset and used to pick the checkpoint, is within 0.25 points of the test score for every model.

![Training loss](assets/fig2_loss.png)

The loss curves plot one batch's loss every 50 steps, so they are noisy. The two objectives have different scales, so they get separate panels.

## Error analysis

`analyze_errors.py` runs the RoBERTa multiple-choice model on the first 5,000 dev blanks: 1,332 errors (73.36% accuracy). The errors are spread over many different idiom pairs. The most frequent confusion occurs only 3 times, and no other pair more than twice. The first six pairs in the script's list (correct → predicted):

| Correct | Predicted | Times |
|---|---|---|
| 如梦初醒 | 恍然大悟 | 3 |
| 裹足不前 | 顾此失彼 | 2 |
| 贤妻良母 | 大家闺秀 | 2 |
| 扬眉吐气 | 欢欣鼓舞 | 2 |
| 久而久之 | 一来二去 | 2 |
| 予取予求 | 为所欲为 | 2 |

Some of these are near-synonyms (如梦初醒 and 恍然大悟 both mean suddenly realising), while others only share a topic (贤妻良母 and 大家闺秀 both describe women).

One case from the file: "……一脚踩在油门上，一脚踩在刹车上，【____】，心态复杂". The correct answer is 瞻前顾后 (hesitating, overcautious), and the model chose 顾此失彼 (attending to one thing and neglecting another). Both fit the image of pressing the accelerator and the brake at once, and only the sentence's overall meaning, hesitation, points to the right one. `results/error_analysis_dev.txt` has the top 20 pairs and 12 error cases with their context.

## Limitations

- **Only 17% of the training data was used:** the first 100,000 blanks in file order, not a random sample. One epoch on all 577,157 blanks would take about 6 hours at the logged speed.
- **Model selection used the first 5,000 dev blanks, not the full dev set.**
- **Each setting was run once, with one seed,** so differences of a few tenths of a point, such as RoBERTa against MacBERT, are within run-to-run noise.
- **The lab report also gives a zero-shot MLM score,** without fine-tuning. That run's output wasn't saved, so it isn't included here.

## Run it

```bash
pip install -r requirements.txt
```

Put the ChID competition files in `chid_competition/` (`train.txt`, `train_answer.csv`, `dev.txt`, `dev_answer.csv`, `test.txt`, `test_answer.csv`, `out.txt`, `out_answer.csv`). Download the encoders to `models/`:

```bash
huggingface-cli download hfl/chinese-roberta-wwm-ext --local-dir ./models/chinese-roberta-wwm-ext
huggingface-cli download hfl/chinese-macbert-base --local-dir ./models/chinese-macbert-base
```

Train and predict (multiple-choice, RoBERTa):

```bash
python train.py --model_path ./models/chinese-roberta-wwm-ext --output_dir ./output \
  --batch_size 8 --grad_accum 2 --epochs 2 --lr 2e-5 --max_len 128 --fp16 \
  --max_train_samples 100000 --max_dev_samples 5000
python predict.py --split test --ckpt ./output/best.pt --fp16 --eval
python predict.py --split out  --ckpt ./output/best.pt --fp16 --eval
```

For MacBERT, pass `--model_path ./models/chinese-macbert-base` to both `train.py` and `predict.py`. For MLM cloze, use `train_mlm.py` and `predict_mlm.py` with `--batch_size 16 --grad_accum 1 --lr 3e-5`.

The predict scripts write `<split>_学号_姓名.csv` (the course's naming rule; set it with `--student`) and print the accuracy with `--eval`. To score your own run with `eval/score.py`, copy the files to `results/predictions/` under the names used there, for example `test_roberta_mc.csv`.

Re-score the saved predictions and redraw the charts:

```bash
python eval/score.py     # results/accuracy.csv, from results/predictions/ and the answer files
python gen_figs.py       # assets/, from results/accuracy.csv and results/logs/
```

## What's here

```
dataset.py, model.py            multiple-choice data pipeline and [CLS] scoring model
train.py, predict.py            multiple-choice training and prediction
mlm_dataset.py, mlm_model.py    MLM cloze data pipeline and scoring model
train_mlm.py, predict_mlm.py    MLM cloze training and prediction
analyze_errors.py               error cases and confused idiom pairs on dev
eval/score.py                   accuracy of the saved predictions
gen_figs.py                     the figures in this README
results/predictions/            test and out predictions of all three models
results/logs/                   training logs and best-checkpoint settings
results/accuracy.csv            scores computed by eval/score.py
results/error_analysis_dev.txt  output of analyze_errors.py
```

The trained weights (about 400 MB each) and the dataset aren't included.

## References

- Zheng, Huang and Sun, *ChID: A Large-scale Chinese IDiom Dataset for Cloze Test*, ACL 2019
- Cui et al., *Pre-Training With Whole Word Masking for Chinese BERT*, IEEE/ACM TASLP 2021
- Cui et al., *Revisiting Pre-Trained Models for Chinese Natural Language Processing* (MacBERT), Findings of EMNLP 2020
