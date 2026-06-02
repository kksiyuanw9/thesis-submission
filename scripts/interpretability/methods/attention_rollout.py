import torch

def get_attention_rollout_scores(model, input_ids, attention_mask):

    model.eval()

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)

    attentions = outputs.attentions
    seq_len = input_ids.size(1)

    joint_attention = torch.eye(seq_len).to(input_ids.device)

    for layer_att in attentions:

        avg_heads = layer_att[0].mean(dim=0)

        adj_att = 0.5 * avg_heads + 0.5 * torch.eye(seq_len).to(input_ids.device)
        adj_att = adj_att / adj_att.sum(dim=-1, keepdim=True)

        joint_attention = torch.matmul(adj_att, joint_attention)


    rollout_tensor = joint_attention[0]

    return rollout_tensor.detach()