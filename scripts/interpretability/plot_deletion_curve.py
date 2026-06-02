import json
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse 

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="sst2", choices=["sst2", "hate"], help="Choose the task: sst2 or hate")
args = parser.parse_args()


def calculate_aopc_at_k(data, grid, k_fraction=1.0):
	idx = np.argmin(np.abs(grid - k_fraction))
	target_grid = grid[:idx+1]

	if data.ndim == 2:
		target_data = data[:, :idx+1]
		return np.trapezoid(target_data, target_grid, axis=1)
	else:
		target_data = data[:idx+1]
		return np.trapezoid(target_data, target_grid)


def plot_and_summarize(results, mode_name):

	grid = np.linspace(0, 1, 100)
	methods = [
		"sg", "sg_rev", 
		"gi", "gi_rev",
		"random",
		"ig", "ig_rev",
		"occlusion", "occlusion_rev",
		"rollout", "rollout_rev"
	]

	names = {
		"sg": "SmoothGrad",
		"sg_rev": "SG-Reverse",
		"gi": "Grad*Input",
		"gi_rev": "GI-Reverse",
		"random": "Random Ranking",
		"ig": "IntegratedGrad",
		"ig_rev": "IG-Reverse",
		"occlusion": "Occlusion",
		"occlusion_rev": "Occ-Reverse",
		"rollout": "Attn_Rollout",
		"rollout_rev": "Roll-Reverse"
	}

	colors = {
		"sg": "#1f77b4",
		"sg_rev": "#aec7e8",
		"gi": "#ff7f0e",
		"gi_rev": "#ffbb78",
		"random": "#7f7f7f",
		"ig": "#2ca02c",
		"ig_rev": "#98df8a",
		"occlusion": "#d62728",
		"occlusion_rev": "#ff9896",
		"rollout": "#9467bd",
		"rollout_rev": "#c5b0d5"
		}

	data_store = {m: {"drops": [], "logits": []} for m in methods}

	print(f"Processing {len(results)} samples.")


	for sample in results:
		for m in methods:
			traj_key = f"trajectory_{m}"
			if traj_key not in sample["trajectories"]:
				continue

			traj = sample["trajectories"][traj_key]
			fracs = [t["fraction"] for t in traj]
			drops = [t["drop"] for t in traj]
			logits = [t["logit"] for t in traj]

			data_store[m]["drops"].append(np.interp(grid, fracs, drops))
			data_store[m]["logits"].append(np.interp(grid, fracs, logits))

	k_list = [0.1, 0.2, 0.5, 1.0]

	print("\n" + "="*180)
	header = f" Mode: {mode_name.upper():<6} | {'Method':<15}"
	for k in k_list:
		header += f" | AOPC@{int(k*100):<2}% (Area / Norm-Avg ± STD)"
	print(header)
	print("-" * 180)

	stats = {}
	for m in methods:

		if not data_store[m]["logits"]:
			continue


		logits_arr = np.array(data_store[m]["logits"])
		drops_arr = np.array(data_store[m]["drops"])

		mean_drop_curve = np.mean(drops_arr, axis=0)

		row_str = f" {'':<11} | {names[m]:<15}"

		for k in k_list:
			mc_aopc = calculate_aopc_at_k(mean_drop_curve, grid, k)
			s_aopcs = calculate_aopc_at_k(drops_arr, grid, k)
			
			norm_mc_aopc = mc_aopc / k
			s_aopcs_norm = s_aopcs / k

			s_mean_norm = np.mean(s_aopcs_norm)
			s_std_norm = np.std(s_aopcs_norm)

			row_str += f" | {mc_aopc:>5.3f} / {norm_mc_aopc:>5.3f} ± {s_std_norm:<5.3f}"
		
		print(row_str)


		stats[m] = {
			"mean_logit": np.mean(logits_arr, axis=0),
			"mean_drop": mean_drop_curve,
			"final_aopc": calculate_aopc_at_k(mean_drop_curve, grid, 1.0)
		}

	print("="*180)

	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18,7))

	for m in stats:

		ls = '-' if not m.endswith("_rev") else '--'
		if m == "random": ls = '-'


		ax1.plot(grid, stats[m]["mean_logit"], color=colors[m],
		   label=names[m], lw=2, linestyle=ls)
		
		label_str = f"{names[m]} (AOPC: {stats[m]['final_aopc']:.2f})"
		ax2.plot(grid, stats[m]["mean_drop"], color=colors[m],
		   label=label_str, lw=2, linestyle=ls)
		

		if not m.endswith("_rev") and m != "random":
			std_drop = np.std(data_store[m]["drops"], axis=0)
			ax2.fill_between(grid,
					stats[m]["mean_drop"] - 0.5 * std_drop,
					stats[m]["mean_drop"] + 0.5 * std_drop,
					color=colors[m], alpha=0.05)
			

	ax1.set_title(f"Logit Deletion Curve ({mode_name})", fontsize=14)
	ax1.set_xlabel("Fraction of Words Removed", fontsize=12)
	ax1.set_ylabel("Target Logit Score", fontsize=12)
	ax1.grid(True, linestyle="--", alpha=0.3)
	ax1.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=9, frameon=True) 

	ax2.set_title(f"AOPC / Accumulated Logit Drop ({mode_name})", fontsize=14)
	ax2.set_xlabel("Fraction of Words Removed", fontsize=12)
	ax2.set_ylabel("Mean Drop from Original", fontsize=12)
	ax2.grid(True, linestyle="--", alpha=0.3)
	ax2.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=9, frameon=True) 

	save_path = os.path.join(OUTPUT_DIR, f"comprehensive_comparison_{mode_name}_{args.task}.png")
	plt.tight_layout()
	plt.savefig(save_path, bbox_inches='tight', dpi=300)
	print(f"\nPlot saved to: {save_path}")


if __name__ == "__main__":
		for mode in ["mask", "pad"]:
			input_path = os.path.join(OUTPUT_DIR, f"deletion_results_{mode}_{args.task}.json")
			if os.path.exists(input_path):
				with open(input_path, "r", encoding="utf-8") as f:
					raw_results = json.load(f)
				plot_and_summarize(raw_results, mode)

