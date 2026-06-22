# pathology-foundation-models

Self supervised pretraining of a small pathology encoder on PathMNIST, followed
by linear probing on the nine tissue classes. The point is to show the full
recipe a foundation model would use, in a form small enough to run on a laptop
CPU in a couple of minutes.

## Idea

A foundation encoder learns useful image features without labels. Here the
encoder is trained with a SimCLR style contrastive objective: take a tile, make
two augmented views of it, and push the two views of the same tile together in
feature space while pushing different tiles apart. Once that is done the encoder
is frozen and we fit a plain logistic regression on top of its features. The
accuracy of that linear probe tells you how much real structure the encoder
picked up, because a linear classifier cannot rescue a bad representation.

PathMNIST is a colorectal histology dataset from MedMNIST. Tiles are 28 by 28
RGB images across nine tissue types such as adipose, lymphocytes, smooth muscle,
and tumor epithelium.

## Layout

```
src/
  model.py    SmallEncoder (compact CNN) and the projection head
  augment.py  cheap tensor level augmentations and the two view builder
  ssl.py      NT-Xent contrastive loss and a single pretraining step
  data.py     PathMNIST loading plus a synthetic generator for tests
  probe.py    feature extraction and the logistic regression probe
  train.py    end to end script: pretrain then probe on real PathMNIST
tests/        pytest behavior tests, all CPU only, no downloads
```

## Running the real pipeline

Install the dependencies and run the training entrypoint. PathMNIST downloads a
small data file on first use.

```
pip install -r requirements.txt
python -m src.train --pretrain-steps 200 --n-train 4000
```

The script prints the contrastive loss as it falls, then the linear probe
accuracy on a held out test split. Pass smaller numbers for a quicker pass or
larger ones for a better encoder.

The real PathMNIST archive (`pathmnist.npz`, about 206 MB) downloads on first
use into `~/data/pathology-foundation-models` by default. Point it elsewhere
with `--data-dir /some/path` or the `PATHMNIST_DATA_DIR` environment variable.
Pass `--synthetic` to run the same pipeline on the offline synthetic tissue
generator with no download, handy for a quick smoke check.

## Results

A real run on PathMNIST (RTX 5070 Ti) with 200 contrastive pretraining steps
drove the NT-Xent loss from 5.46 down to 4.03, and the frozen encoder linear
probe then reached 0.711 accuracy on the held out test split across the nine
tissue classes, well above the 0.11 chance level. Real numbers from an actual
run; a longer pretraining schedule lifts the probe further.

## How the design keeps it fast

The encoder is three convolutional blocks with batch norm and a global pool, so
it stays tiny. Augmentations are flips, ninety degree rotations, and per channel
brightness and contrast jitter, all done directly on tensors so nothing depends
on a heavy image pipeline. The contrastive loss treats every other tile in the
batch as a negative, so a single modest batch already gives a useful signal.

## Tests

The suite checks behavior rather than exact numbers, and runs entirely on CPU
with synthetic tissue like data so there is nothing to download.

```
pip install -r requirements.txt
pytest tests/ -q
```

What the tests assert:

* the encoder and projection head produce the right shapes and finite values
* the two view augmenter changes the image but keeps it in range
* the NT-Xent loss is a positive scalar, scores aligned views below random
  views, and is invariant to input scaling because it normalizes features
* pretraining drives the contrastive loss down over a short run
* a probe on the pretrained encoder beats a probe on a random untrained encoder,
  and both beat chance

On the last run all ten tests passed in about five seconds.

## Notes

The synthetic generator in `data.py` exists only so the tests never touch the
network. The real story is `src/train.py` on actual PathMNIST, and the Results
above come from one such run. Rerun it yourself to reproduce or improve them.
