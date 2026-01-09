# Datacrine: Label Ambiguity Analysis for SMS Spam Classification

This repository contains the implementation and experimental evaluation of
Datacrine, a conservative pipeline for identifying and auditing potentially
label-ambiguous samples in text classification datasets.

The study focuses on the SMS Spam Collection dataset and evaluates whether
excluding high-confidence ambiguous samples improves downstream classifier
performance.

---

## Repository Structure

- src/        Core pipeline implementation  
- notebook/   Jupyter notebook used for experiments  
- outputs/    Audit logs and review artifacts  

---

## Dataset

Experiments use the SMS Spam Collection dataset.

Download it from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/ml/datasets/sms+spam+collection

Save the raw file as:

SMSSpamCollection

---

## Running the Experiments

1. Install dependencies:
pip install -r requirements.txt

2. Open and run:
notebook/DataCrine_SMS.ipynb

Run all cells top-to-bottom.

Outputs will be generated in the outputs/ directory.

---

## Notes

This project is part of an academic bachelor thesis and prioritizes
a controlled, auditable evaluation over state-of-the-art performance.
