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

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Set global font to Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 20

# Data
tools = ['perform_comparison', 'enable_search', 'relevance_analysis', 'locate_evidence']
data = {
  'USMLE STEP 1': [0.94, 0.38, 1.42, 1.42],
  'USMLE STEP 2': [0.94, 0.47, 1.82, 1.96],
  'USMLE STEP 3': [0.96, 0.57, 2.15, 2.32],
}

# Plot settings
x = np.arange(len(tools))
num_groups = len(data)
width = 0.22  # width of each bar

# Color palette (colorblind friendly)
colors = ['lightblue', 'lightgreen', 'lightpink']
hatches = ['///', '\\\\\\', 'xxx']  # Different hatch patterns for each group
labels = list(data.keys())

fig, ax = plt.subplots(figsize=(10, 6))

# Plot bars with proper offsets and hash patterns
for i, (label, color, hatch) in enumerate(zip(labels, colors, hatches)):
    offset = (i - (num_groups - 1) / 2) * width
    ax.bar(
        x + offset,
        data[label],
        width,
        label=label,
        color=color,
        edgecolor='black',
        linewidth=0.7,
        hatch=hatch
    )
  
# Axis labels and title
ax.set_ylabel('Average tool usage', fontsize=20, labelpad=20, fontweight='bold')

# X-axis ticks and labels
ax.set_xticks(x)
ax.set_xticklabels(tools, rotation=25, ha='right', fontsize=18)

# Legend outside the plot on the upper left
ax.legend(loc='upper left', bbox_to_anchor=(0.05, 1), borderaxespad=0, fontsize=16)

# Grid and ticks
ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.xaxis.grid(False)
ax.minorticks_on()
ax.tick_params(axis='both', which='major', length=7)
ax.tick_params(axis='both', which='minor', length=4)

# Remove spines for a cleaner look
for spine in ax.spines.values():
    spine.set_visible(False)
  
plt.tight_layout(rect=[0, 0, 0.85, 1])  # leave space for legend

# Save figure as high-quality JPEG
fig.savefig('multiple_choice_tool_usage_plot.jpeg', format='jpeg', bbox_inches='tight', dpi=600)

plt.show()
