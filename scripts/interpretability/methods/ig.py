import torch
from captum.attr import IntegratedGradients

def get_ig_scores(model, input_ids, attention_mask, pred_class, n_steps=50):

    model.eval()
    
    def forward_func(inputs_embeds):
        outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        return outputs.logits[:, pred_class]

    ig = IntegratedGradients(forward_func)
    
    embedding_layer = model.get_input_embeddings()
    input_embeds = embedding_layer(input_ids).detach()

    
    attributions = ig.attribute(input_embeds, n_steps=n_steps)

    ig_tensor = attributions.sum(dim=-1).squeeze(0)

    return ig_tensor.detach()