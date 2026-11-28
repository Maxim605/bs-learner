import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 150,
})

def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n\r')
            if line:
                data.append(json.loads(line))
    return data

train = load_jsonl('author_profiling_data/train.jsonl')
valid = load_jsonl('author_profiling_data/valid.jsonl')
test = load_jsonl('author_profiling_data/test.jsonl')

total = len(train) + len(valid) + len(test)
print('Train:', len(train), 'Valid:', len(valid), 'Test:', len(test), 'Total:', total)

# ---- Split-wise gender ----
split_gender = {}
for name, split in [('train', train), ('valid', valid), ('test', test)]:
    split_gender[name] = {}
    for g in ['female', 'male']:
        split_gender[name][g] = sum(1 for d in split if d['gender'] == g)

# ---- Figure 1: Gender distribution overall + by split ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
genders = ['female', 'male']
counts = [6783, 6665]
colors = ['#E74C3C', '#3498DB']
bars = ax.bar(genders, counts, color=colors, edgecolor='white', width=0.55)
ax.set_title('Распределение по полу (всё подмножество, n=13448)', fontweight='bold')
ax.set_ylabel('Количество текстов')
ax.set_ylim(0, 7500)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80, f'{cnt}\n({cnt/total*100:.1f}%)',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = axes[1]
splits = ['train', 'valid', 'test']
x = np.arange(len(splits))
width = 0.32
for i, g in enumerate(genders):
    vals = [split_gender[s][g] for s in splits]
    bars = ax.bar(x + i*width, vals, width, label=g.capitalize(), color=colors[i], edgecolor='white')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30, str(v),
                ha='center', va='bottom', fontsize=9)
ax.set_title('Пол по сплитам', fontweight='bold')
ax.set_xticks(x + width/2)
ax.set_xticklabels(['train (9564)', 'valid (1320)', 'test (2564)'])
ax.set_ylabel('Количество текстов')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('author_profiling_data/gender_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved gender_distribution.png')

# ---- Figure 2: Age distribution histogram ----
fig, ax = plt.subplots(figsize=(12, 5.5))

ages = [d['age'] for d in train + valid + test]
n, bins, patches = ax.hist(ages, bins=range(10, 85, 5), color='#3498DB', edgecolor='white', alpha=0.85)
ax.set_title('Распределение возраста авторов (n=13448)', fontweight='bold')
ax.set_xlabel('Возраст (лет)')
ax.set_ylabel('Количество текстов')
ax.set_xlim(10, 80)
ax.axvline(np.mean(ages), color='#E74C3C', linestyle='--', linewidth=2, label=f'Среднее: {np.mean(ages):.1f}')
ax.axvline(np.median(ages), color='#2ECC71', linestyle='--', linewidth=2, label=f'Медиана: {np.median(ages):.0f}')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
plt.tight_layout()
plt.savefig('author_profiling_data/age_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved age_distribution.png')

# ---- Figure 3: Age groups bar chart ----
fig, ax = plt.subplots(figsize=(10, 5.5))

age_group_order = ['0-19', '20-29', '30-39', '40-49', '50+']
group_labels = ['0\u201319', '20\u201329', '30\u201339', '40\u201349', '50+']
group_colors = ['#F39C12', '#3498DB', '#2ECC71', '#E74C3C', '#9B59B6']
group_counts = [1125, 5889, 3719, 1707, 1008]

bars = ax.bar(group_labels, group_counts, color=group_colors, edgecolor='white', width=0.6)
ax.set_title('Распределение по возрастным группам (n=13448)', fontweight='bold')
ax.set_ylabel('Количество текстов')
ax.set_ylim(0, 6500)
for bar, cnt in zip(bars, group_counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f'{cnt}\n({cnt/total*100:.1f}%)',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('author_profiling_data/age_groups.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved age_groups.png')

# ---- Figure 4: Text length (characters) histogram ----
fig, ax = plt.subplots(figsize=(12, 5.5))

chars = [len(d['text']) for d in train + valid + test]
n, bins, patches = ax.hist(chars, bins=60, color='#9B59B6', edgecolor='white', alpha=0.85)
ax.set_title('Распределение длины текста (количество символов, n=13448)', fontweight='bold')
ax.set_xlabel('Количество символов')
ax.set_ylabel('Количество текстов')
ax.axvline(np.mean(chars), color='#E74C3C', linestyle='--', linewidth=2, label=f'Среднее: {np.mean(chars):.0f}')
ax.axvline(np.median(chars), color='#2ECC71', linestyle='--', linewidth=2, label=f'Медиана: {np.median(chars):.0f}')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('author_profiling_data/text_length_chars.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved text_length_chars.png')

# ---- Figure 5: Text length (words) histogram ----
fig, ax = plt.subplots(figsize=(12, 5.5))

words = [len(d['text'].split()) for d in train + valid + test]
n, bins, patches = ax.hist(words, bins=60, color='#1ABC9C', edgecolor='white', alpha=0.85)
ax.set_title('Распределение длины текста (количество слов, n=13448)', fontweight='bold')
ax.set_xlabel('Количество слов')
ax.set_ylabel('Количество текстов')
ax.axvline(np.mean(words), color='#E74C3C', linestyle='--', linewidth=2, label=f'Среднее: {np.mean(words):.1f}')
ax.axvline(np.median(words), color='#2ECC71', linestyle='--', linewidth=2, label=f'Медиана: {np.median(words):.0f}')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('author_profiling_data/text_length_words.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved text_length_words.png')

# ---- Bonus: Split-wise age group chart ----
fig, ax = plt.subplots(figsize=(10, 5.5))

splits_labels = ['train', 'valid', 'test']
split_age_data = {}
for s in splits_labels:
    split_age_data[s] = [0]*5
    for d in {'train': train, 'valid': valid, 'test': test}[s]:
        ag = d['age_group']
        if ag in age_group_order:
            split_age_data[s][age_group_order.index(ag)] += 1

width = 0.25
x = np.arange(len(age_group_order))
for i, s in enumerate(splits_labels):
    bars = ax.bar(x + i*width, split_age_data[s], width, label=s.capitalize(), edgecolor='white')
    for bar, v in zip(bars, split_age_data[s]):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15, str(v), ha='center', va='bottom', fontsize=8)

ax.set_title('Возрастные группы по сплитам', fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(['0\u201319', '20\u201329', '30\u201339', '40\u201349', '50+'], fontsize=9)
ax.set_ylabel('Количество текстов')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('author_profiling_data/age_groups_by_split.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved age_groups_by_split.png')

# ---- Summary ----
print()
print('=== Summary ===')
print(f'Всего текстов: {total}')
print(f'Пол: female={6783} ({6783/total*100:.1f}%), male={6665} ({6665/total*100:.1f}%)')
print(f'Возраст: min={min(ages)}, max={max(ages)}, mean={sum(ages)/total:.1f}, median={sorted(ages)[total//2]}')
print(f'Длина текста (символы): min={min(chars)}, max={max(chars)}, mean={sum(chars)/total:.1f}, median={sorted(chars)[total//2]}')
print(f'Длина текста (слова): min={min(words)}, max={max(words)}, mean={sum(words)/total:.1f}, median={sorted(words)[total//2]}')
print()
print('All diagrams saved to author_profiling_data/')
