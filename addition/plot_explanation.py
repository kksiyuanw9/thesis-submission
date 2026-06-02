import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, output_attentions=True).to(device)
model.eval()

text = "The movie is not bad, but not particularly good either."


enc = tokenizer(text, return_tensors="pt")
input_ids = enc["input_ids"].to(device)
attention_mask = enc["attention_mask"].to(device)

tokens = tokenizer.convert_ids_to_tokens(input_ids[0])


def strip_special(tokens, scores):
    keep = []
    for i, t in enumerate(tokens):
        if t not in ["[CLS]", "[SEP]"]:
            keep.append(i)
    tokens2 = [tokens[i] for i in keep]
    scores2 = scores[keep]
    return tokens2, scores2


with torch.no_grad():
    outputs = model(input_ids, attention_mask=attention_mask)
logits = outputs.logits
probs = F.softmax(logits, dim=-1)
pred_class = torch.argmax(probs, dim=-1).item()

print("Prediction:", "Positive" if pred_class == 1 else "Negative", probs[0][pred_class].item())

embedding_layer = model.get_input_embeddings()


input_embeds = embedding_layer(input_ids)
input_embeds.requires_grad_(True)
input_embeds.retain_grad()

outputs = model(inputs_embeds=input_embeds, attention_mask=attention_mask)
score = outputs.logits[0, pred_class]
model.zero_grad()
score.backward()

saliency = input_embeds.grad.abs().sum(dim=-1)[0].detach().cpu().numpy()


def integrated_gradients(input_ids, baseline_ids, steps=20):
    input_emb = embedding_layer(input_ids).detach()
    baseline_emb = embedding_layer(baseline_ids).detach()

    total_grad = torch.zeros_like(input_emb)
    for alpha in np.linspace(0, 1, steps):
        emb = baseline_emb + alpha * (input_emb - baseline_emb)
        emb = emb.clone().detach().requires_grad_(True)

        model.zero_grad()
        outputs = model(inputs_embeds=emb, attention_mask=attention_mask)
        score = outputs.logits[0, pred_class]
        score.backward()

        grad = emb.grad.detach()
        total_grad += grad

    avg_grad = total_grad / steps
    ig = (input_emb - baseline_emb) * avg_grad
    return ig.abs().sum(dim=-1)[0].cpu().numpy()

baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
ig_scores = integrated_gradients(input_ids, baseline_ids)


with torch.no_grad():
    outputs = model(input_ids, attention_mask=attention_mask)
attentions = outputs.attentions 

last_att = attentions[-1][0] 
attn_scores = last_att.mean(dim=0).sum(dim=0).cpu().numpy()


def occlusion_scores(input_ids, mask_token_id):
    base_prob = probs[0][pred_class].item()
    scores = []

    for i in range(input_ids.shape[1]):
        occluded = input_ids.clone()
        occluded[0, i] = mask_token_id

        with torch.no_grad():
            out = model(occluded, attention_mask=attention_mask)
            p = F.softmax(out.logits, dim=-1)[0, pred_class].item()

        scores.append(base_prob - p)

    return np.array(scores)

mask_id = tokenizer.mask_token_id or tokenizer.pad_token_id
occ_scores = occlusion_scores(input_ids, mask_id)


def normalize(x):
    x = np.array(x)
    if x.max() - x.min() < 1e-8:
        return np.zeros_like(x)
    return (x - x.min()) / (x.max() - x.min())

saliency = normalize(saliency)
ig_scores = normalize(ig_scores)
attn_scores = normalize(attn_scores)
occ_scores = normalize(occ_scores)


tokens_vis, saliency = strip_special(tokens, saliency)
_, ig_scores = strip_special(tokens, ig_scores)
_, attn_scores = strip_special(tokens, attn_scores)
_, occ_scores = strip_special(tokens, occ_scores)


methods = [
    ("Saliency", saliency),
    ("Integrated Gradients", ig_scores),
    ("Attention", attn_scores),
    ("Occlusion", occ_scores),
]

fig = plt.figure(figsize=(20, 5))

left_margin = 0.15
plot_width = 0.82
plot_height = 0.08  

axes = [
    fig.add_axes([left_margin, 0.78, plot_width, plot_height]), 
    fig.add_axes([left_margin, 0.58, plot_width, plot_height]), 
    fig.add_axes([left_margin, 0.38, plot_width, plot_height]),
    fig.add_axes([left_margin, 0.18, plot_width, plot_height]), 
]

im = None
not_indices = [i for i, t in enumerate(tokens_vis) if t == "not"]

for ax, (name, scores) in zip(axes, methods):
    im = ax.imshow([scores], cmap="Reds", aspect="auto", vmin=0, vmax=1)

    ax.set_ylabel(name, rotation=0, labelpad=25, fontsize=11, va='center', ha='right')
    ax.set_yticks([])

    for idx in not_indices:
        score_val = scores[idx]
        if name == "Occlusion" and score_val > 0.6:
            ax.add_patch(plt.Rectangle((idx-0.5, -0.5), 1, 1,
                                        fill=False, edgecolor='blue', linewidth=2))
        if name == "Attention" and score_val < 0.2:
            ax.add_patch(plt.Rectangle((idx-0.5, -0.5), 1, 1,
                                        fill=False, edgecolor='green', linewidth=2))
            
    
    if ax != axes[-1]:
        ax.set_xticks([])
    else:
        ax.set_xticks(range(len(tokens_vis)))
    
        ax.set_xticklabels(tokens_vis, fontsize=11, rotation=30, ha="right")

cbar_ax = fig.add_axes([0.4, 0.03, 0.2, 0.025])
cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
cbar.set_label("Normalized importance", fontsize=11)

pred_label = "Positive" if pred_class == 1 else "Negative"
pred_conf = probs[0][pred_class].item()
fig.suptitle(f"Prediction: {pred_label} (confidence={pred_conf:.2f})", fontsize=13, y=0.95)


plt.savefig("explanation_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()
