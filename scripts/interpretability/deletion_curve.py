import torch
import numpy as np

def aggregate_to_word_level(saliency, word_ids, method="mean"):
	word_scores = {}
	for i, wid in enumerate(word_ids):
		if wid is None:
			continue
		word_scores.setdefault(wid, []).append(float(saliency[i].item()))
		
	if method == "sum":
		return {wid: np.sum(val) for wid, val in word_scores.items()}
	else:
		return {wid: np.mean(val) for wid, val in word_scores.items()}


def deletion_curve_word_level(model, tokenizer, input_ids, attention_mask, word_ids, word_scores, pred_class, words_text, mode="mask"):
	
	sorted_word_ids = sorted(word_scores.keys(), key=lambda x: word_scores[x], reverse=True)
	ranking_words = [words_text[wid] for wid in sorted_word_ids]

	current_ids = input_ids.clone()
	current_mask = attention_mask.clone()


	with torch.no_grad():
		initial_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
		initial_logits = initial_outputs.logits[0]
		initial_logit = initial_logits[pred_class].item()
		initial_prob = torch.softmax(initial_logits, dim=-1)[pred_class].item()

		other_class = 1 - pred_class
		initial_margin = initial_logit - initial_logits[other_class].item()

	trajectory = [{
		"fraction": 0.0,
		"removed_word": "None",
		"removed_id": -1,
		"position": -1,
		"logit": float(initial_logit),
		"prob": float(initial_prob),
		"margin": float(initial_margin),
		"drop": 0.0,
		"pred_label": int(pred_class),
		"pred_prob": float(initial_prob)
	}]


	total_words = len(sorted_word_ids)


	for step, word_id in enumerate(sorted_word_ids):

		removed_word = words_text[word_id]

		for i, wid in enumerate(word_ids):
			if wid == word_id:
				if mode == "mask":
					current_ids[0, i] = tokenizer.mask_token_id
					current_mask[0, i] = 1
				else:
					current_ids[0, i] = tokenizer.pad_token_id
					current_mask[0, i] = 0

		with torch.no_grad():
			outputs = model(input_ids=current_ids, attention_mask=current_mask)

		logits = outputs.logits[0]
		probs = torch.softmax(logits, dim=-1)
		target_logit = logits[pred_class].item()

		current_pred = torch.argmax(logits).item()
		current_pred_prob = probs[current_pred].item()

		other_class = 1 - pred_class
		margin = target_logit - logits[other_class].item()

		trajectory.append({
			"fraction": float((step + 1) / total_words),
			"removed_word": removed_word,
			"removed_id": int(word_id),
			"position": int(word_id),
			"logit": float(target_logit),
			"prob": float(probs[pred_class].item()),
			"margin": margin,
			"drop": initial_logit - target_logit,
			"pred_label": int(current_pred),
			"pred_prob": float(current_pred_prob)
		})

	return trajectory, ranking_words
