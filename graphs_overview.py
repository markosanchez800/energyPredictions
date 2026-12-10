# overview figure of our pipeline for the paper
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    ("UCI household power data", "2,075,259 one-minute\nreadings (2006-2010)"),
    ("Cleaning", "drop missing '?' rows,\ndrop days < 90% complete"),
    ("Daily features (16)", "today's averages, 6 lags,\nday/month as sin & cos"),
    ("Time-based split", "train 1,089 days\ntest 273 days"),
    ("Models", "naive baselines, Linear,\nRidge, RF, MLP, LSTM"),
    ("Evaluation", "test MAE / RMSE / R²,\n5-fold time series CV,\nerror analysis"),
]
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.set_xlim(0, 3); ax.set_ylim(0, 2); ax.axis('off')
pos = [(0, 1), (1, 1), (2, 1), (2, 0), (1, 0), (0, 0)]   # snake: left->right on top, right->left on bottom
for (title, sub), (c, r) in zip(steps, pos):
    x, y = c + 0.06, r + 0.12
    ax.add_patch(FancyBboxPatch((x, y), 0.88, 0.76, boxstyle="round,pad=0.02", fc="#e8f0fb", ec="#2f5d9e", lw=1.2))
    ax.text(x + 0.44, y + 0.56, title, ha='center', va='center', fontsize=8.5, fontweight='bold')
    ax.text(x + 0.44, y + 0.26, sub, ha='center', va='center', fontsize=7)
arrow = dict(arrowstyle='->', color='#2f5d9e', lw=1.3)
ax.annotate('', xy=(1.06, 1.5), xytext=(0.94, 1.5), arrowprops=arrow)
ax.annotate('', xy=(2.06, 1.5), xytext=(1.94, 1.5), arrowprops=arrow)
ax.annotate('', xy=(2.5, 0.88), xytext=(2.5, 1.12), arrowprops=arrow)
ax.annotate('', xy=(1.94, 0.5), xytext=(2.06, 0.5), arrowprops=arrow)
ax.annotate('', xy=(0.94, 0.5), xytext=(1.06, 0.5), arrowprops=arrow)
plt.tight_layout()
plt.savefig('graphs/overview.png', dpi=200, bbox_inches='tight')
print('saved graphs/overview.png')
