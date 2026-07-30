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
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams


# Set global font to Times New Roman
rcParams['font.family'] = 'Times New Roman'
rcParams['font.size'] = 18

df = pd.read_csv("filename.csv")
benchmarks = ["USMLE Step 1", "USMLE Step 2", "USMLE Step 3"]
df = df[df["Benchmark"].isin(benchmarks)]


df['Tool'] = df['Tool'].replace({
    'relevance_analysis': 'Relevance Analysis',
    'locate_evidence': 'Locate Evidence'
})


usage_counts = df.groupby(['Benchmark', 'Tool', 'Usage']).size().reset_index(name='Count')
usage_counts['Proportion'] = usage_counts.groupby(['Benchmark', 'Tool'])['Count'].transform(lambda x: x / x.sum())

usage_levels = sorted(usage_counts['Usage'].unique())
tools = ['Relevance Analysis', 'Locate Evidence']
benchmarks = df['Benchmark'].unique()
bar_width = 0.4


fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(benchmarks))
colors = sns.color_palette("Paired", n_colors=8)

# Define hatch patterns for each usage level
hatches = [
    '///', '\\\\\\', 'xxx', '---', '+++', 'ooo', '***', '...',
    '/x', '\\o', '|-', '+.', 'o-', 'x.'
]
for j, tool in enumerate(tools):
    bottoms = np.zeros(len(benchmarks))
    for i, usage in enumerate(usage_levels):
        heights = []
        for bm in benchmarks:
            match = usage_counts[(usage_counts['Benchmark'] == bm) &
                                 (usage_counts['Tool'] == tool) &
                                 (usage_counts['Usage'] == usage)]
            if not match.empty:
                heights.append(match['Proportion'].values[0])
            else:
                heights.append(0)
        ax.bar(
            x + (j - 0.5) * bar_width,
            heights,
            bar_width,
            bottom=bottoms,
            color=colors[i],
            edgecolor='black',
            hatch=hatches[i % len(hatches)],  # Add hatch pattern here
            label=f'{usage}' if j == 0 else None
        )
        bottoms += heights
        
        
ax.set_xticks(x)
ax.set_xticklabels(benchmarks, rotation=0, ha='center', fontweight='bold')#, fontsize=10)
ax.set_ylabel('Proportion', fontsize=20, labelpad=20, fontweight='bold')
#ax.set_title("Tool Usage Distribution Across Benchmarks")
ax.legend(title='Usage', bbox_to_anchor=(1.05, 1), loc='upper left')


for idx, bm in enumerate(benchmarks):
    ax.text(x[idx] - bar_width/2, -0.025, 'Relevance\nAnalysis', ha='center', va='top', fontsize=16)
    ax.text(x[idx] + bar_width/2, -0.025, 'Locate\nEvidence', ha='center', va='top', fontsize=16)


ax.set_ylim(-0.15, 1.05)

plt.tight_layout()
plt.box(False)
plt.savefig("tool_usage_distribution.jpeg", format='jpeg', bbox_inches='tight', dpi=600)
plt.show()
