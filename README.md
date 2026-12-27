# Spoken Grammar Scoring

Predicts a grammar score from 0 to 5 for a recording of someone speaking. Built for the SHL intern hiring assessment on Kaggle.

[![CI](https://github.com/Swetanshu575/Grammer-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/Swetanshu575/Grammer-Model/actions/workflows/ci.yml)

```mermaid
flowchart LR
    A[Audio clip] --> B[20 MFCCs per frame] --> C[Mean and spread of each] --> D[Random forest] --> E[Score 0 to 5]
```

## Results so far

The notebook trained on 444 clips and predicted 195 test clips. Its R² of 0.91 and correlation of 0.98 were measured **on the training clips**, so they show how well the model remembers and not how well it generalises.

`score.py` measures this properly with 5-fold cross-validation and compares it with always guessing the average. The competition audio is not in this repository, so its scores still need to be added here.

MFCCs describe how a voice sounds, not which words were used, so they are a weak signal for grammar. The second notebook tries a better route: transcribe the speech with Whisper, then ask a language model to grade and correct the sentence.

## Run it

```bash
git clone https://github.com/Swetanshu575/Grammer-Model.git
cd Grammer-Model
pip install -r requirements.txt
python score.py --data dataset --submit submission.csv
```

## Files

| File | Purpose |
| --- | --- |
| `score.py` | Features, model, cross-validation and submission |
| `notebooks/grammar_scoring.ipynb` | The original competition notebook |
| `notebooks/spoken_grammar_feedback.ipynb` | Whisper transcription and grammar feedback |
| `submission.csv` | The predictions that were submitted |

The feedback notebook reads `GROQ_API_KEY` and `OPENAI_API_KEY` from the environment.

## Licence

[MIT](LICENSE)
