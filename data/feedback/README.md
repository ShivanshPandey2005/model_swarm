# Escalation Feedback Loop (Rule 5)

Every escalation resolved by an operator in `review/app.py` writes a JSON record and links the crop under `data/feedback/`.
Every two weeks, retrain the child responsible for the highest escalation volume, run `make test-all`, and deploy only if the regression gate passes.
