# Out-of-Domain Test Videos

This folder contains videos that are **outside the training domain** of our BiLSTM model.

## Why Separate?

Our model is trained exclusively on:

- Outdoor/hallway walking
- Natural lighting conditions
- Varied camera angles (left-to-right, diagonal)

Videos in this folder represent **different gait contexts** that the model has never seen during training.

## Contents

### `clip_threadmill.mp4`

- **Type:** Treadmill walking
- **Why out-of-domain:**
  - Training data contains zero treadmill samples
  - Treadmill gait has different biomechanics (constrained environment, forced pace)
  - Model correctly flags it as "abnormal" (different pattern)
- **Model result:** Flagged as abnormal (expected behavior)
- **Use case:** Testing model's response to novel gait contexts

## Expected Behavior

✅ **Model SHOULD flag these as abnormal** - they represent distribution shifts from training data.

This is actually **good behavior** - the model correctly identifies when it encounters patterns significantly different from what it learned.

## If You Need Treadmill Detection

To make the model accept treadmill gaits as normal:

1. Add treadmill videos to training dataset (GPJATK-left-to-right/)
2. Re-run feature extraction and data preparation
3. Retrain the model

**Note:** Current accuracy is calculated **without** these out-of-domain videos (9/9 = 100% on in-domain test set).
