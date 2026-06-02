import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import json
from tqdm import tqdm
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

CURRENT_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

output_path = os.path.join(OUTPUT_DIR, "inference_results_hate.json")
print("Saving Hate Speech results to:", output_path)

model_name = "cardiffnlp/twitter-roberta-base-hate"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.to(device)

model.eval()

dataset = load_dataset("tweet_eval", "hate", split="validation")


results = []

for example in tqdm(dataset, desc="Inferring Hate Speech"):

	text = example["text"]
	gold_label = example["label"]


	inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
	inputs = {k: v.to(device) for k, v in inputs.items()}

	with torch.no_grad():
		outputs = model(**inputs)

	logits = outputs.logits
	probs = F.softmax(logits, dim=-1)

	pred_label = torch.argmax(logits, dim=-1).item()
	confidence = probs[0, pred_label].item()

	result = {
        "text": text,
        "gold_label": gold_label,
        "pred_label": pred_label,
        "confidence": confidence,
        "logits": logits.squeeze().tolist(),
        "probs": probs.squeeze().tolist()
    }

	if pred_label == gold_label:
		results.append(result)

with open(output_path, "w", encoding="utf-8") as f:
	json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Collected {len(results)} correct samples for Hate Speech task.")