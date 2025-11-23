# Advanced Time Series Forecasting with Neural State Space Models (NSSMs)

This repository contains a compact, reproducible implementation of a Neural State Space Model (NSSM) for multi-step time-series forecasting using PyTorch, plus a synthetic dataset generator, baseline LSTM, training and evaluation scripts, and guidance to reproduce results.

**What you get (zip contents):**
- `data/` : synthetic datasets generator script and example CSV.
- `models/` : model implementations (nssm.py, baselines.py).
- `train.py` : training script for NSSM and baseline LSTM.
- `evaluate.py` : evaluation script to compare models and produce simple metrics/plots.
- `notebook.ipynb` : short Jupyter notebook walkthrough.
- `requirements.txt` : Python dependencies.
- `README.md` : this file with quick instructions.
- `project_title_screenshot.png` : the screenshot you provided included as reference.
- `LICENSE` : MIT license.

**Quick instructions (simple):**
1. Create a Python virtual environment and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Generate synthetic data (trend + seasonality + noise + optional chaotic component):
   ```bash
   python data/generate_synthetic.py --out data/synth.csv --n-samples 10000
   ```
3. Train NSSM (default) for a few epochs to sanity-check:
   ```bash
   python train.py --model nssm --data data/synth.csv --epochs 5 --save models/nssm_ckpt.pt
   ```
4. Train baseline LSTM:
   ```bash
   python train.py --model lstm --data data/synth.csv --epochs 5 --save models/lstm_ckpt.pt
   ```
5. Evaluate:
   ```bash
   python evaluate.py --model-file models/nssm_ckpt.pt --data data/synth.csv
   ```

This project is intentionally compact and clear for learning and extension. See the `notebook.ipynb` for a short walkthrough of model behaviour.

