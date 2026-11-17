import sys, glob, json
sys.path.insert(0, r'C:\PROJECT\Mentra-Ai\src')
from mentra.data.documents import load_documents, validate_documents

print('=== PP1 FINAL VALIDATION ===')
dir_path = r'C:\PROJECT\Mentra-Ai\datasets\curricula\english\kicd_pp1_english_language_activities_v1.0.0'
all_records = []
for f in glob.glob(dir_path + r'\**\*.jsonl', recursive=True):
    with open(f, 'r', encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

try:
    validated = validate_documents(all_records)
    print('PASS:', len(validated), 'records valid')
except Exception as e:
    print('FAIL:', e)

print('Total:', len(all_records), 'records')
train = len([r for r in all_records if r['split'] == 'train'])
dev = len([r for r in all_records if r['split'] == 'development'])
print('Train:', train)
print('Dev:', dev)

from collections import Counter
strands = Counter(r['kicd_strand'] for r in all_records)
print('Strands:', dict(strands))

themes = Counter(r['theme'] for r in all_records)
for t, c in sorted(themes.items()):
    print('  {}: {}'.format(t, c))