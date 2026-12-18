# Part B — Neural Network Challenger

## Architecture and parameter verification

- Input features: 30
- Hidden layers: 64 and 32 units.
- BatchNorm precedes ReLU in both hidden layers.
- Output layer: one logit, without BatchNorm or ReLU.
- Linear layers use Kaiming initialisation.
- Formula parameter count: 4289
- PyTorch parameter count: 4289
- Parameter-count assertion: passed.

## Training configuration

- Device: cpu
- Training/validation split: 80/20, stratified, seed 42
- Batch size: 256
- Positive class weight: 14.277445
- Loss: BCEWithLogitsLoss with positive-class weighting.
- Optimiser: Adam, learning rate 0.001.
- Scheduler: ReduceLROnPlateau, mode=max, factor=0.5, patience=3.
- Early stopping: patience 8, maximum 60 epochs.
- Training stopped at epoch 14; early-stopping patience was exhausted.
- Best epoch: 6
- Best validation PR-AUC: 0.209961

## Epoch history

| Epoch | Train loss | Validation loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|---:|
| 1 | 1.324547 | 1.224147 | 0.117526 | 0.00100000 |
| 2 | 1.190419 | 1.167758 | 0.172666 | 0.00100000 |
| 3 | 1.136954 | 1.154149 | 0.194946 | 0.00100000 |
| 4 | 1.112147 | 1.141078 | 0.205715 | 0.00100000 |
| 5 | 1.085772 | 1.140046 | 0.200887 | 0.00100000 |
| 6 | 1.068480 | 1.130347 | 0.209961 | 0.00100000 |
| 7 | 1.051181 | 1.130077 | 0.206523 | 0.00100000 |
| 8 | 1.033368 | 1.134516 | 0.204853 | 0.00100000 |
| 9 | 1.017773 | 1.139207 | 0.200603 | 0.00100000 |
| 10 | 1.009292 | 1.142300 | 0.196319 | 0.00050000 |
| 11 | 0.997558 | 1.140221 | 0.201444 | 0.00050000 |
| 12 | 0.987661 | 1.149705 | 0.196900 | 0.00050000 |
| 13 | 0.975493 | 1.146174 | 0.200005 | 0.00050000 |
| 14 | 0.973224 | 1.147231 | 0.201154 | 0.00025000 |

## Checkpoint verification

- Saved checkpoint: `models\cancel_mlp.pt`
- Maximum validation-logit difference after reload: 0.0000000000
- Reload assertion (tolerance 1e-6): passed.

## Test-set comparison

- Operating threshold for both models: 0.11
- Cost function: `(120 * FN + 15 * FP) / N * 1000`.

| Model | PR-AUC | Precision | Recall | Cost (INR / 1,000 orders) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 Logistic Regression | 0.255288 | 0.209424 | 0.509554 | 5756.69 | 1933 | 302 | 77 | 80 |
| Neural Network | 0.216084 | 0.066610 | 0.993631 | 13758.36 | 49 | 2186 | 1 | 156 |

## Recommendation

Retain Stage 2 Logistic Regression as the preferred operational model. Both models were evaluated on the same untouched test set using the Stage 2 threshold of 0.11. Logistic Regression achieved higher PR-AUC (0.2553 versus 0.2161) and lower operating cost (INR 5756.69 versus INR 13758.36 per 1,000 orders). The neural network achieved higher recall (0.9936 versus 0.5096), but its precision was lower (0.0666 versus 0.2094), producing substantially more false positives. Logistic Regression is also simpler to interpret and maintain. The neural network is therefore a useful challenger, but is not recommended for operational replacement.

## Preprocessing note

The fitted Stage 2 feature builder and preprocessor were reused without refitting to preserve feature parity with the Logistic Regression model. The stratified validation split was made after transformation. Consequently, validation observations influenced the fitted preprocessing statistics and feature transformations. This design supports a like-for-like challenger comparison but is a limitation of the validation procedure.
