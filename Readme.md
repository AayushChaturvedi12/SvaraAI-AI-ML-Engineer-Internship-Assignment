ML/NLP Pipeline – Core Task

This project builds a simple text classification pipeline to categorize email replies into three classes:

Positive → Interested in meeting/demo

Negative → Not interested / rejection

Neutral → Non-committal or irrelevant

The goal is to benchmark a baseline ML model against a fine-tuned transformer model and decide which one is more suitable for production.

📂 Dataset

Input: CSV file of email replies.

Each row contains:

text → the email reply content

label → one of {positive, negative, neutral}

🛠️ Tasks

Data Preprocessing

Handle missing values.

Clean text (lowercasing, punctuation removal, stopword handling).

Tokenization.

Baseline Model

Train a traditional ML model (e.g., Logistic Regression, LightGBM) on TF-IDF features.

Evaluate performance.

Transformer Model

Fine-tune a small transformer (e.g., DistilBERT from Hugging Face).

Use transformers + datasets libraries.

Evaluation

Metrics: Accuracy + F1 Score.

Compare baseline vs transformer.

Analysis

Discuss trade-offs (accuracy, training time, inference speed, deployment complexity).

Recommend which model to use in production.

📊 Expected Workflow
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run preprocessing + baseline model
python baseline.py

# 3. Fine-tune transformer model
python train_transformer.py

# 4. Evaluate & compare
python evaluate.py

🔧 Tech Stack

Python 3.9+

Libraries:

pandas, scikit-learn, lightgbm

transformers, datasets, torch

matplotlib / seaborn (optional for visualization)

🚀 Deliverables

Preprocessing script (preprocess.py)

Baseline model script (baseline.py)

Transformer fine-tuning script (train_transformer.py)

Evaluation script (evaluate.py)

Report comparing results

✅ Production Recommendation

Baseline model → Fast, lightweight, explainable. Good for quick deployment with limited resources.

Transformer model → Higher accuracy & F1. Better for nuanced text understanding but heavier to deploy.

The final recommendation depends on your deployment constraints:

If latency + resources matter → go with baseline.

If accuracy is critical → use DistilBERT fine-tuned model.