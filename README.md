# Mood Classifier
Detects a human face and classifies its mood as Happy, Sad, Angry, Surprised or Neutral in the browser, using a model trained in Teachable Machine.

## Run
    python -m http.server 8000
Open http://localhost:8000

## Model
The `model/` folder holds an image model trained in Google Teachable Machine on five classes: Happy, Sad, Angry, Surprised, Neutral.
Face detection uses [@vladmandic/face-api](https://github.com/vladmandic/face-api) (MIT). If `model/` is removed, the app falls back to that library's pre-trained expression model.

## Limits
It reads facial expressions, not true feelings. Lighting, angle and occlusion affect results.
