# coding=utf-8
#
# GNU Affero General Public License v3.0 License
#
# Agentic Memory-augmented Retrieval and Evidence Grounding for Medical Question-answering Tasks
# Shuyue Jia, Subhrangshu Bit, Varuna H. Jasodanand, Yi Liu, Vijaya B. Kolachalama
# International Journal of Medical Informatics
# Paper: https://www.sciencedirect.com/science/article/pii/S1386505626000791
# Supplementary Material: https://ars.els-cdn.com/content/image/1-s2.0-S1386505626000791-mmc1.pdf
# Slides: https://shuyuej.com/files/Presentation/Evidence-Retrieval-and-Grounding.pdf
# Copyright (C) 2026 Kolachalama Laboratory at Boston University
#
# @article{Jia2026agenticsystem,
#     title = {Agentic memory-augmented retrieval and evidence grounding for medical question-answering tasks},
#     author = {Shuyue Jia and Subhrangshu Bit and Varuna H. Jasodanand and Yi Liu and Vijaya B. Kolachalama},
#     journal = {International Journal of Medical Informatics},
#     volume = {212},
#     pages = {106339},
#     year = {2026},
#     issn = {1386-5056},
#     doi = {https://doi.org/10.1016/j.ijmedinf.2026.106339},
#     url = {https://www.sciencedirect.com/science/article/pii/S1386505626000791},
# }

import pandas as pd
import seaborn as sns
from matplotlib import rcParams
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Set global font to Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 32

sns.set(font='Times New Roman', font_scale=1.8, style="white")

df = pd.read_csv('Figure-3.csv')

gpt4_step1 = 80.67
gpt4_step2 = 81.67
gpt4_step3 = 89.78

df['USMLE Step 1_diff'] = ((df['USMLE Step 1'] - gpt4_step1) / gpt4_step1) * 100
df['USMLE Step 2_diff'] = ((df['USMLE Step 2'] - gpt4_step2) / gpt4_step2) * 100
df['USMLE Step 3_diff'] = ((df['USMLE Step 3'] - gpt4_step3) / gpt4_step3) * 100
df['USMLE Step 1_diff'] = df['USMLE Step 1_diff'].round(2)
df['USMLE Step 2_diff'] = df['USMLE Step 2_diff'].round(2)
df['USMLE Step 3_diff'] = df['USMLE Step 3_diff'].round(2)

melted_df = pd.melt(df, 
	id_vars=['TopR'], 
	value_vars=['USMLE Step 1_diff', 'USMLE Step 2_diff', 'USMLE Step 3_diff'],
	var_name='USMLE Step', 
	value_name='Percentage Difference')

plt.figure(figsize=(14, 8))
sns.set_style("white")

# Configuration dictionaries
steps = melted_df['USMLE Step'].unique()
colors = {'USMLE Step 1_diff': '#2A5D8F', 'USMLE Step 2_diff': '#23814B', 'USMLE Step 3_diff': '#A6372A'}
step_labels = {
	'USMLE Step 1_diff': 'USMLE Step 1',
	'USMLE Step 2_diff': 'USMLE Step 2',
	'USMLE Step 3_diff': 'USMLE Step 3'
}
linestyles = {
	'USMLE Step 1_diff': 'dashed',
	'USMLE Step 2_diff': '-',
	'USMLE Step 3_diff': 'dotted'
}
markers = {
	'USMLE Step 1_diff': 'o',  # Circle
	'USMLE Step 2_diff': '^',  # Triangle
	'USMLE Step 3_diff': 's'   # Square
}

x_categories = melted_df['TopR'].unique()
x_dict = {cat: i for i, cat in enumerate(x_categories)}
plt.axhline(y=0, color='black', linestyle='-', alpha=0.7)

# For custom legend
legend_elements = []

for step in ['USMLE Step 1_diff', 'USMLE Step 2_diff', 'USMLE Step 3_diff']:
	step_data = melted_df[melted_df['USMLE Step'] == step]
	x_pos = [x_dict[topr] for topr in step_data['TopR']]
	y_vals = step_data['Percentage Difference'].values
	
	# Scatter points with different markers
	plt.scatter(
		x=x_pos, 
		y=y_vals,
		s=100,
		marker=markers[step],  # Different marker for each step
		color=colors[step], 
		alpha=0.7
	)
	
	# Annotate
	for x, y in zip(x_pos, y_vals):
		y_offset = 8 if step != 'USMLE Step 3_diff' else -25
		plt.annotate(f"{y:.1f}%", 
			(x, y),
			xytext=(0, y_offset), 
			textcoords='offset points',
			ha='center', 
			va='bottom', 
			fontsize=28, 
			fontname='Times New Roman'
		)
		
	# Connect dots with lines
	plt.plot(
		x_pos, y_vals, 
		color=colors[step], 
		alpha=0.7, 
		linewidth=4, 
		linestyle=linestyles[step]
	)
	
	# Custom legend entries
	legend_elements.append(
		Line2D([0], [0], 
				marker=markers[step], 
				color=colors[step], 
				label=step_labels[step],
				linestyle=linestyles[step],
				markersize=10,
				linewidth=4)
	)

plt.xlabel('TopR', fontsize=28, labelpad=10, fontweight='bold', fontname='Times New Roman')
plt.ylabel('Relative difference', fontsize=28, labelpad=10, fontweight='bold', fontname='Times New Roman')
plt.xticks(range(len(x_categories)), x_categories, fontsize=28, fontname='Times New Roman')
plt.yticks(fontsize=28, fontname='Times New Roman')

plt.legend(handles=legend_elements, loc='lower right', borderaxespad=1, fontsize=28, prop={'family': 'Times New Roman'})
plt.tight_layout()
plt.box(False)

plt.savefig('context_length_ablation_plot.pdf', format='pdf', bbox_inches='tight', dpi=600)
plt.show()

