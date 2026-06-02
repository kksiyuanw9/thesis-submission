import torch

def get_occlusion_scores(model, tokenizer, input_ids, attention_mask, pred_class, word_ids, mode="mask"):

    model.eval()


    if mode == "mask":
        fill_id = tokenizer.mask_token_id
    else:
        fill_id = tokenizer.pad_token_id

    with torch.no_grad():
        base_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        base_logit = base_outputs.logits[0, pred_class].item()

    seq_len = input_ids.size(1)
    
    occlusion_tensor = torch.zeros(seq_len).to(input_ids.device)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

    unique_word_ids = set([w_id for w_id in word_ids if w_id is not None])

    for current_word_id in unique_word_ids:

        token_indices = [idx for idx, w_id in enumerate(word_ids) if w_id == current_word_id]

        perturbed_input_ids = input_ids.clone()
        current_mask = attention_mask.clone()

        for idx in token_indices:
            perturbed_input_ids[0, idx] = fill_id
            if mode != "mask":
                current_mask[0, idx] = 0

        with torch.no_grad():
            outputs = model(input_ids=perturbed_input_ids, attention_mask=current_mask)
            perturbed_logit = outputs.logits[0, pred_class].item()


        word_loss = base_logit - perturbed_logit

        for idx in token_indices:
            occlusion_tensor[idx] = word_loss

    return occlusion_tensor.detach()