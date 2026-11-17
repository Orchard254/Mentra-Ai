import sys, glob, json
from collections import Counter

dir_path = r'C:\PROJECT\Mentra-Ai\datasets\curricula\english\kicd_pp1_english_language_activities_v1.0.0'
all_records = []
for f in glob.glob(dir_path + r'\**\*.jsonl', recursive=True):
    with open(f, 'r', encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

# Check merged records specifically
merged = [r for r in all_records if r['sub_strand'] == 'merged']
original = [r for r in all_records if r['sub_strand'] != 'merged']

print('=== MERGED RECORDS ANALYSIS ===')
print(f'Merged: {len(merged)} records')
print(f'Original: {len(original)} records')

# Sources of merged records
sources = Counter(r.get('original_dataset', 'unknown') for r in merged)
print(f'Merged sources: {dict(sources)}')

# Check content quality of merged
print('\n--- Sample Merged Records ---')
for r in merged[:3]:
    print(f'  ID: {r["id"]}')
    print(f'  Source: {r.get("original_dataset", "unknown")}')
    print(f'  Original ID: {r.get("original_id", "unknown")}')
    print(f'  Theme: {r["theme"]}')
    print(f'  KICD Strand: {r["kicd_strand"]}')
    print(f'  Text: {r["text"][:150]}')
    print()

# Check text lengths
lengths = [len(r['text']) for r in all_records]
print(f'Text length: min={min(lengths)}, max={max(lengths)}, avg={sum(lengths)/len(lengths):.0f}')

# Check theme coverage completeness
print('\n--- KICD PP1 Theme Coverage ---')
kicd_themes = ['Greetings and Farewell', 'Myself', 'My Family', 'My Home', 'My Neighbourhood', 'My School']
kicd_strands = ['listening_speaking', 'reading', 'writing']
for theme in kicd_themes:
    for strand in kicd_strands:
        count = len([r for r in all_records if r['theme'] == theme and r['kicd_strand'] == strand])
        print(f'  {theme} / {strand}: {count} records')

# Check if lessons cover the full KICD sub-strand curriculum
print('\n--- Sub-strand Coverage (should have 3 listening, 3 listening, 4 reading, 2 writing, etc.) ---')
sub_strands = Counter(r['sub_strand'] for r in all_records)
for ss, count in sorted(sub_strands.items()):
    if ss != 'merged':
        print(f'  {ss}: {count} records')