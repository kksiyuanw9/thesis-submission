import torch

def compute_smoothgrad(model, input_ids, attention_mask, pred_class, n_samples=10, noise_std=0.01):

	embedding_layer = model.get_input_embeddings()
	input_embeds = embedding_layer(input_ids).detach()
	total_abs_grad = 0

	for _ in range(n_samples):
		noise = torch.randn_like(input_embeds) * noise_std
		noisy_embeds = (input_embeds + noise).clone().detach()
		noisy_embeds.requires_grad_(True)

		outputs = model(inputs_embeds=noisy_embeds, attention_mask=attention_mask)
		logits = outputs.logits

		model.zero_grad()
		logits[0, pred_class].backward()

		total_abs_grad += noisy_embeds.grad.abs()

	avg_abs_grad = total_abs_grad / n_samples
	saliency = avg_abs_grad.sum(dim=-1).squeeze()

	return saliency.detach()

def compute_grad_times_input(model, input_ids, attention_mask, pred_class):

	embedding_layer = model.get_input_embeddings()
	embeds = embedding_layer(input_ids).detach()
	embeds.requires_grad_(True)

	outputs = model(inputs_embeds=embeds, attention_mask=attention_mask)
	logits = outputs.logits
    
	model.zero_grad()
	logits[0, pred_class].backward()

	grad = embeds.grad

	saliency = (grad * embeds).sum(dim=-1).squeeze()

	return saliency.detach()
