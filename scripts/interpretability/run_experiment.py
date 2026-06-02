import torch
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import os
import random
import numpy as np
import argparse

from methods.saliency import compute_smoothgrad, compute_grad_times_input
from deletion_curve import aggregate_to_word_level, deletion_curve_word_level

from methods.ig import get_ig_scores
from methods.occlusion import get_occlusion_scores
from methods.attention_rollout import get_attention_rollout_scores


parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="sst2", choices=["sst2", "hate"], help="Choose the task: sst2 or hate")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


CURRENT_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


if args.task == "sst2":
	model_name = "distilbert-base-uncased-finetuned-sst-2-english"
	input_filename = "inference_results.json"
else:
	model_name = "cardiffnlp/twitter-roberta-base-hate"
	input_filename = "inference_results_hate.json"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name,
														   attn_implementation="eager")
model.to(device)
model.eval()

inference_results_path = os.path.join(OUTPUT_DIR, input_filename)
with open(inference_results_path, "r", encoding="utf-8") as f:
	dataset = json.load(f)

deletion_modes = ["mask", "pad"]

for mode in deletion_modes:
	results = []
	output_path = os.path.join(OUTPUT_DIR, f"deletion_results_{mode}_{args.task}.json")
	print(f"\n>>> Starting Experiment: TASK={args.task.upper()}, Mode={mode.upper()}")
	
	for example in tqdm(dataset):
		text = example["text"]
		label = example["gold_label"]
		
		encoding = tokenizer(text, return_tensors="pt", truncation=True).to(device)
		input_ids, word_ids = encoding["input_ids"], encoding.word_ids()
		attention_mask = encoding["attention_mask"]
		
		tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
		words_text = {}
		for i, wid in enumerate(word_ids):
			if wid is not None:
				words_text.setdefault(wid, []).append(tokens[i])
		words_text = {k: "".join([t.replace("##", "") for t in v]) for k, v in words_text.items()}
		words = [words_text[k] for k in sorted(words_text.keys())]
		
		
		with torch.no_grad():
			outputs = model(**encoding)
			logits = outputs.logits[0]
			probs = torch.softmax(logits, dim=-1)
			
		pred_class = torch.argmax(logits).item()
		if pred_class != label:
			continue
		
		
		saliency_sg = compute_smoothgrad(model, input_ids, attention_mask, pred_class)
		saliency_gi = compute_grad_times_input(model, input_ids, attention_mask, pred_class)

		saliency_ig = get_ig_scores(model, input_ids, attention_mask, pred_class)
		saliency_occ = get_occlusion_scores(model, tokenizer, input_ids, attention_mask, pred_class, word_ids=word_ids, mode=mode)
		saliency_roll = get_attention_rollout_scores(model, input_ids, attention_mask)
		
		word_sg = aggregate_to_word_level(saliency_sg, word_ids, method="mean")
		word_gi = aggregate_to_word_level(saliency_gi, word_ids, method="sum")

		word_ig = aggregate_to_word_level(saliency_ig, word_ids, method="sum")
		word_occ = aggregate_to_word_level(saliency_occ, word_ids, method="mean")
		word_roll = aggregate_to_word_level(saliency_roll, word_ids, method="mean")

		
		all_wids = list(word_sg.keys())


		random_seeds = [42, 123, 777, 2024, 999]
		all_random_trajs = []
		
		for seed in random_seeds:
			random.seed(seed)
			word_random_scores = {wid: random.random() for wid in all_wids}
			t_rand, _ = deletion_curve_word_level(
				model, tokenizer, input_ids, attention_mask, word_ids,
				word_random_scores, pred_class, words_text, mode=mode
			)
			all_random_trajs.append(t_rand)
			
		avg_random_traj = []
		num_steps = len(all_random_trajs[0])
		
		for i in range(num_steps):
			avg_step = {
				"fraction": all_random_trajs[0][i]["fraction"],
				"removed_word": "MultipleRandom",
				"removed_id": None,
				"position": None,
				"logit": float(np.mean([traj[i]["logit"] for traj in all_random_trajs])),
				"prob": float(np.mean([traj[i]["prob"] for traj in all_random_trajs])),
				"margin": float(np.mean([traj[i]["margin"] for traj in all_random_trajs])),
				"drop": float(np.mean([traj[i]["drop"] for traj in all_random_trajs])),
				"pred_label": all_random_trajs[0][i]["pred_label"],
				"pred_prob": float(np.mean([traj[i]["pred_prob"] for traj in all_random_trajs]))
				}
			avg_random_traj.append(avg_step)
			
		
		word_sg_rev = {wid: -word_sg[wid] for wid in all_wids}
		word_gi_rev = {wid: -word_gi[wid] for wid in all_wids}
		
		methods = {"sg": word_sg,
			 "sg_rev": word_sg_rev,
			 "gi": word_gi,
			 "gi_rev": word_gi_rev,
			 "ig": word_ig,
			 "ig_rev": {wid: -word_ig[wid] for wid in all_wids},
			 "occlusion": word_occ,
			 "occlusion_rev": {wid: -word_occ[wid] for wid in all_wids},
			 "rollout": word_roll,
			 "rollout_rev": {wid: -word_roll[wid] for wid in all_wids}
			 }
		
		trajs = {}
		rankings = {}
		
		for m_name, m_scores in methods.items():
			t, r = deletion_curve_word_level(model, tokenizer, input_ids, attention_mask, word_ids, m_scores, pred_class, words_text, mode=mode)
			trajs[m_name], rankings[m_name] = t, r
			
		trajs["random"] = avg_random_traj
		rankings["random"] = ["Randomly Shuffled"] * len(all_wids)
		
		results.append({
			"meta": {
				"text": text,
				"gold_label": label,
				"pred_label": pred_class,
				"original_prob": float(probs[pred_class].item()),
				"tokens": tokens,
				"words": words
				},
			"word_scores":{
				"sg": word_sg,
				"gi": word_gi,
				"ig": word_ig,
				"occlusion": word_occ,
				"rollout": word_roll
				},
			"rankings": rankings,
			"trajectories": {f"trajectory_{k}": v for k, v in trajs.items()}
			})
		
		
	with open(output_path, "w", encoding="utf-8") as f:
		json.dump(results, f, indent=2)
	print(f"\nExperiment finished. Task {args.task} Mode {mode} saved to: {output_path}")
