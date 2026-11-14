"""From a completely new extraction validate weights, tests and one seed rerun."""
from pathlib import Path
from zipfile import ZipFile
import hashlib, json, shutil, subprocess, sys
root=Path(__file__).resolve().parent.parent
archive=root/'mentra_e119_relational_transfer.zip'
new=root/'mentra_e119_clean_verify'
if new.exists():shutil.rmtree(new)
new.mkdir()
with ZipFile(archive) as z:z.extractall(new)
manifest=json.loads((new/'E119_SHA256_MANIFEST.json').read_text())
for name,digest in manifest.items():
    p=new/name
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
print('verified_file_hashes',len(manifest),flush=True)
result=subprocess.run([sys.executable,'-m','pytest','-q','test_e119_relations.py'],cwd=new/'mentra_e119',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
print('tests',result.stdout.strip(),flush=True)
sys.path.insert(0,str(new/'mentra_e119'))
from e119_relational_transfer import train_seed, fingerprint
from e119_composition import evaluate
saved=json.loads((new/'mentra_e119'/'results'/'seed_1301'/'report.json').read_text())
saved_comp=json.loads((new/'mentra_e119'/'results'/'composition.json').read_text())['1301']
rerun=train_seed(1301)
assert rerun['memory_fingerprint']==saved['memory_fingerprint']
assert rerun['cue_fingerprint']==saved['cue_fingerprint']
for split in ('train','dev','paraphrase','novel_cue','relation_shuffled_paraphrase'):
    assert rerun['evaluation'][split]['correct']==saved['evaluation'][split]['correct']
rerun_comp=evaluate(1301)
assert rerun_comp['zero_shot_derived_part_correct']==saved_comp['zero_shot_derived_part_correct']
from e119_composition import TypeLinkLearner
import torch
ck=torch.load(new/'mentra_e119'/'results'/'seed_1301'/'type_links.pt',weights_only=True)
old_ck=torch.load(root/'mentra_e119'/'results'/'seed_1301'/'type_links.pt',weights_only=True)
assert ck['fingerprint']==old_ck['fingerprint']
print('seed1301_retrain_identical',{'relation_memory':saved['memory_fingerprint'],'cue':saved['cue_fingerprint'],'alias_link':ck['fingerprint']},flush=True)