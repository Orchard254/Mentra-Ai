import sys, glob, json, hashlib
from collections import Counter
sys.path.insert(0, r'C:\PROJECT\Mentra-Ai\src')
from mentra.data.documents import load_documents, select

# Load PP1 dataset
dir_path = r'C:\PROJECT\Mentra-Ai\datasets\curricula\english\kicd_pp1_english_language_activities_v1.0.0'
all_records = []
for f in glob.glob(dir_path + r'\**\*.jsonl', recursive=True):
    with open(f, 'r', encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

print('=== PP1 DATASET QUALITY ANALYSIS ===')
print(f'Total records: {len(all_records)}')
print(f'Train: {len([r for r in all_records if r["split"] == "train"])}')
print(f'Dev: {len([r for r in all_records if r["split"] == "development"])}')

# Check schema compliance
print('\n--- Schema Compliance ---')
required_fields = ['id', 'text', 'split', 'sha256', 'license', 'approved', 'consent', 'language', 'stage', 'family', 'template_family', 'version', 'storage_location', 'provenance', 'source_batch', 'educational_level', 'theme', 'sub_strand', 'kicd_strand']
for field in required_fields:
    missing = sum(1 for r in all_records if field not in r)
    print(f'  {field}: {"OK" if missing == 0 else f"MISSING in {missing} records"}')

# Check stages
stages = Counter(r['stage'] for r in all_records)
print(f'\n--- Mentra Stages ---')
for stage, count in stages.items():
    print(f'  {stage}: {count}')

# Check KICD strands
strands = Counter(r['kicd_strand'] for r in all_records)
print(f'\n--- KICD Strands ---')
for strand, count in strands.items():
    print(f'  {strand}: {count}')

# Check themes
themes = Counter(r['theme'] for r in all_records)
print(f'\n--- Themes ---')
for theme, count in themes.items():
    print(f'  {theme}: {count}')

# Check sub-strands
sub_strands = Counter(r['sub_strand'] for r in all_records)
print(f'\n--- Sub-strands ---')
for ss, count in sub_strands.items():
    print(f'  {ss}: {count}')

# Check unique families
families = Counter(r['family'] for r in all_records)
print(f'\n--- Unique Families: {len(families)} ---')

# Check SHA256 validity
sha_errors = 0
for r in all_records:
    expected = hashlib.sha256(r['text'].encode('utf-8')).hexdigest()
    if r['sha256'] != expected:
        sha_errors += 1
print(f'\n--- SHA256 Validation: {"OK" if sha_errors == 0 else f"{sha_errors} ERRORS"} ---')

# Check consent/license
print(f'\n--- Rights ---')
print(f'  License: {Counter(r["license"] for r in all_records)}')
print(f'  Approved: {Counter(r["approved"] for r in all_records)}')
print(f'  Consent present: {all("consent" in r and r["consent"] for r in all_records)}')

# Sample texts
print(f'\n--- Sample Records ---')
for i, r in enumerate(all_records[:5]):
    print(f'\nRecord {i+1}:')
    print(f'  ID: {r["id"]}')
    print(f'  Split: {r["split"]}')
    print(f'  Stage: {r["stage"]}')
    print(f'  KICD Strand: {r["kicd_strand"]}')
    print(f'  Theme: {r["theme"]}')
    print(f'  Sub-strand: {r["sub_strand"]}')
    print(f'  Text: {r["text"][:120]}...')