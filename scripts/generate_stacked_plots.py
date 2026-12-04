import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_DIR / "data" / "logs_detallados_benchmark_4metodos_2026-11-22.csv"

# Load data
data = defaultdict(list)
with open(CSV_PATH, mode='r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        data[row['metodo']].append({
            'paso': float(row['paso']) / 1000.0,  # en miles de pasos (k)
            'recompensa': float(row['recompensa_acumulada']),
            'longitud': float(row['longitud_episodio']),
            'algoritmo': row['algoritmo']
        })

# Method config
methods = [
    {
        'id': 'Drone_PPO',
        'label': 'PPO Base (On-Policy)',
        'color': '#0d6efd',  # Azul IEEE
        'marker': 'o',
        'markevery': 7
    },
    {
        'id': 'Drone_SAC',
        'label': 'SAC (Off-Policy Máx. Entropía)',
        'color': '#fd7e14',  # Naranja intenso
        'marker': 's',
        'markevery': 7
    },
    {
        'id': 'Drone_Curiosity',
        'label': 'PPO + Curiosity (ICM)',
        'color': '#198754',  # Verde esmeralda
        'marker': '^',
        'markevery': 7
    },
    {
        'id': 'Drone_RND',
        'label': 'PPO + RND (Destilación)',
        'color': '#6f42c1',  # Púrpura real
        'marker': 'D',
        'markevery': 7
    }
]

# Configure typography
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['mathtext.fontset'] = 'cm'

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8.6, 5.8), sharex=True, dpi=300)

lines = []
labels = []

# --- Subplot 1: Recompensa ---
for m in methods:
    pts = data[m['id']]
    x = np.array([p['paso'] for p in pts])
    y = np.array([p['recompensa'] for p in pts])
    
    line, = ax1.plot(x, y, label=m['label'], color=m['color'], linestyle='-', 
                     linewidth=1.7, marker=m['marker'], markevery=m['markevery'], 
                     markersize=5, alpha=0.92)
    lines.append(line)
    labels.append(m['label'])

ax1.set_ylabel(r'Recompensa Media ($R_t$)', fontsize=10, fontweight='bold')
ax1.set_title('(a) Curvas de Convergencia de Recompensa Acumulada Media', fontsize=11, fontweight='bold', pad=9)
ax1.set_ylim(-18, 24)
ax1.set_xlim(-5, 505)
ax1.axhline(0, color='#666666', linestyle='--', linewidth=0.9, alpha=0.7)
ax1.grid(True, linestyle=':', color='#bbbbbb', linewidth=0.7, alpha=0.8)

# Callout annotation for SAC outlier peak in Subplot 1
ax1.annotate(r'$\uparrow$ Pico exploratorio SAC: $+132.75$ (Paso $55\text{k}$)', 
             xy=(55, 23.5), xytext=(12, 17.5),
             arrowprops=dict(arrowstyle='->', color='#d63384', lw=1.5, connectionstyle="arc3,rad=-0.12"),
             fontsize=8.5, fontweight='bold', color='#a0153e',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff0f5', edgecolor='#d63384', lw=1.0, alpha=0.95))

# --- Subplot 2: Longitud de Episodio ---
for m in methods:
    pts = data[m['id']]
    x = np.array([p['paso'] for p in pts])
    y = np.array([p['longitud'] for p in pts])
    
    ax2.plot(x, y, label=m['label'], color=m['color'], linestyle='-', 
             linewidth=1.7, marker=m['marker'], markevery=m['markevery'], 
             markersize=5, alpha=0.92)

ax2.set_ylabel('Longitud de Episodio (Pasos)', fontsize=10, fontweight='bold')
ax2.set_xlabel(r'Pasos de Entrenamiento ($\times 10^3$)', fontsize=10, fontweight='bold')
ax2.set_title('(b) Evolución de la Longitud Media de Episodio (Eficiencia y Rapidez de Navegación)', fontsize=11, fontweight='bold', pad=9)
ax2.set_ylim(0, 560)
ax2.set_xlim(-5, 505)
ax2.grid(True, linestyle=':', color='#bbbbbb', linewidth=0.7, alpha=0.8)

# Callout annotation for SAC length outlier in Subplot 2 (placed in upper right area x=240k, y=490 with arrow to 55k)
ax2.annotate(r'$\uparrow$ Fase exploratoria SAC: picos de $10{,}296$ pasos ($55\text{k}$) y $4{,}759$ pasos ($70\text{k}$)', 
             xy=(55, 545), xytext=(225, 495),
             arrowprops=dict(arrowstyle='->', color='#d63384', lw=1.4, connectionstyle="arc3,rad=0.08"),
             fontsize=8.2, fontweight='bold', color='#a0153e',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff0f5', edgecolor='#d63384', lw=1.0, alpha=0.95))

# Single shared legend positioned above the subplots
fig.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, 0.985), ncol=4,
           frameon=True, edgecolor='#cccccc', facecolor='#fbfbfb', framealpha=0.95,
           fontsize=9, handlelength=2.2, handletextpad=0.6, columnspacing=1.8,
           borderpad=0.5)

plt.subplots_adjust(top=0.89, bottom=0.09, left=0.08, right=0.97, hspace=0.28)

out_path = REPO_DIR / "outputs" / "plots" / "panel_comparativo_rendimiento.png"
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, dpi=300)
print("Saved to", out_path)
