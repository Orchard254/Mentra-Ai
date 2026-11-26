"""Pre-registered novel-label composition lesson (research/NOVEL_LABEL_COMPOSITION_LESSON_PLAN.md).

Research arm only: no ledger write, no promotion. Trains the accepted three-hop student on
three-fact chains whose labels are NOVEL, and gates on a DIFFERENT held-novel vocabulary with
held-out question phrasings. Full three-hop/category/two-hop rehearsal + 3000 abstain rows.
"""
from __future__ import annotations
import argparse, json, random, re, string, time
from pathlib import Path

import torch
from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.artifacts.checkpoints import file_sha256
from mentra.curriculum.planner import accepted
from mentra.data.documents import select, windows
from mentra.evaluation.language import next_token_metrics
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions, train
from consolidate_lessons import load_prior_records, read_jsonl, EARLY_TRAIN_SETS
from category_relation_lesson import (make_doc, detailed_exam, build_category_rows,
                                      TRAIN_FORMS as CAT_FORMS, TRAIN_NONCE, SEALED_NONCE, EXAM_SEED,
                                      make_patient_rows, make_twofact_items)
from three_hop_lesson import build_3hop_rows, build_3hop_broken, TRAIN_THIRD, HELD_THIRD
from two_hop_chaining_lesson import build_chain_rows as build_2hop_rows, TRAIN_CHAIN_FORMS as HOP2_FORMS
from context_facts import FORMS as CF, PURPOSES, fact_rows
from greetings_lesson import NAMES_TRAIN, greeting_rows
from semantic_roles import NOUNS as SN, role_rows
from surface_form import PRIOR_EXAMS, cue_free_variant
from theme_composition import THEMES, construction_rows, paragraph_rows
from transformations import transform_rows
from word_classes import word_class_rows
import role_generalization as rg, negative_facts as nf

LEDGER = Path('output/academy/ledger')
TOK = Path('runs/fresh-academy-v2/tokenizer.json')
QUESTION = 'Is {a} in the {q} group?'
TRAIN_THIRD_FORMS = [
    'The {c} is in the {s} group.',
    'The {c} belongs to the {s} group.',
    'The {c} is a member of the {s} group.',
]
# Complete-recipe design (COMPLETE_RECIPE_FRESH_PLAN.md): 8 cover-balanced trained phrasings.
COMPLETE_TRAIN_FORMS = TRAIN_THIRD_FORMS + [
    'The {c} falls into the {s} group.',
    'The {c} is listed in the {s} group.',
    'The {c} is placed in the {s} group.',
    'The {c} is categorized in the {s} group.',
    'The {c} is part of the {s} group.',
]
HELD_THIRD_FORMS = [
    'The {c} is classified in the {s} group.',
    'The {c} is one of the {s} group.',
]
# Consistent (parent, category, superfamily) triples — disjoint vocabularies.
TRAIN_TRIPLES = [('wren','glide','aerial'), ('thorn','drift','damp'), ('vane','bloom','gloss'),
                 ('lint','shard','brine'), ('moss','pulse','ember'), ('fern','tide','hollow'),
                 ('quil','flare','solar'), ('rost','gale','brisk'), ('skep','mire','loamy'),
                 ('tram','frost','crisp'), ('nent','glint','sheen'), ('pork','dune','arid')]
HELD_TRIPLES = [('sorn','flim','zephy'), ('dake','grom','lume'), ('pel','pesh','doria'),
                ('vusk','tarrow','karn'), ('yent','vume','ossen'), ('mori','zil','vay')]
ENTITIES = ['blik', 'chom', 'durn', 'flet', 'grib', 'hulk', 'jond', 'klap', 'murn', 'nork',
            'polt', 'quirk', 'rosk', 'sken', 'tral', 'vimm', 'womp', 'yall', 'zorn', 'kael',
            'pike', 'dolt', 'fenk', 'gorm', 'hark', 'jute', 'kest', 'lorn', 'mazz', 'nuff']


def build_rows(triples, forms, split, seed, count, broken=False):
    """Balanced minimal pairs: identical passage, only the queried superfamily changes."""
    rng = random.Random(seed)
    anchors = [(a, t, fi) for fi in range(len(forms)) for a in ENTITIES for t in triples]
    rng.shuffle(anchors)
    rows, seen = [], set()
    for a, (b, c, s), fi in anchors[:count]:
        passage = f'{a} is a young {b}. The {b} is a {c}. {forms[fi].format(c=c, s=s)}'
        others = [t[2] for t in triples if t[2] != s]
        if not others:
            continue
        for want, q in (('yes', s), ('no', rng.choice(others))):
            text = f'{passage} {QUESTION.format(a=a, q=q)}\n{want}.'
            if text in seen:
                continue
            seen.add(text)
            rows.append(make_doc(f'nl-{split}-{len(rows):06d}', text, split,
                                 f'novel-label:{split}:v1'))
    return rows


def build_broken(triples, forms, split, seed, count):
    """Third fact about a DIFFERENT category; query its superfamily => no."""
    rng = random.Random(seed)
    rows, seen = [], set()
    anchors = [(a, t1, t2, fi) for fi in range(len(forms)) for a in ENTITIES
               for t1 in triples for t2 in triples if t1[2] != t2[2]]
    rng.shuffle(anchors)
    for a, (b, c, s), (_, c2, s2), fi in anchors[:count]:
        passage = f'{a} is a young {b}. The {b} is a {c}. {forms[fi].format(c=c2, s=s2)}'
        text = f'{passage} {QUESTION.format(a=a, q=s2)}\nno.'
        if text in seen:
            continue
        seen.add(text)
        rows.append(make_doc(f'nlbroken-{split}-{len(rows):06d}', text, split,
                             f'novel-broken:{split}:v1'))
    return rows


_FRESH_ID = 0


def reset_fresh_id() -> None:
    """Start a fresh ID sequence so record construction is independent of call history."""
    global _FRESH_ID
    _FRESH_ID = 0


def _fresh_id(prefix: str, split: str) -> str:
    """Single global counter: IDs must be unique ACROSS row groups, not within each one."""
    global _FRESH_ID
    _FRESH_ID += 1
    return f'{prefix}-{split}-{_FRESH_ID:07d}'


class FreshVocab:
    """Deterministic, byte-trained, fixed-length labels with train/held string disjointness.

    Contract from research/DESIGN_FUTURE_PROOFING.md: labels are lowercase ASCII letters (all
    trained byte tokens), fixed length, generated from one seed, and split into disjoint pools.
    Each pool string is used at most twice (as a category or superfamily label).
    """
    def __init__(self, seed: int, n_train: int = 6000, n_held: int = 2400, length: int = 6,
                 exclude: set[str] | None = None, n_sub: int = 1200):
        rng = random.Random(seed)
        seen, pool = set(exclude or ()), []
        while len(pool) < n_train + n_held + n_sub:
            s = ''.join(rng.choice(string.ascii_lowercase) for _ in range(length))
            if s not in seen:
                seen.add(s); pool.append(s)
        self.train, self.held = pool[:n_train], pool[n_train:n_train + n_held]
        self.sub_train = pool[n_train + n_held:n_train + n_held + n_sub // 2]
        self.sub_held = pool[n_train + n_held + n_sub // 2:]
        self._cursor = {'train': 0, 'sealed': 0, 'development': 0, 'held': 0}
        self._sub_cursor = {'train': 0, 'sealed': 0, 'development': 0}

    def triple(self, split: str) -> tuple[str, str, str]:
        pool = self.train if split == 'train' else self.held
        i = self._cursor.setdefault(split, 0)
        self._cursor[split] = i + 3
        if i + 3 > len(pool):
            raise RuntimeError('fresh label pool exhausted')
        return pool[i], pool[i + 1], pool[i + 2]

    def other_s(self, split: str, s: str) -> str:
        pool = self.train if split == 'train' else self.held
        i = (pool.index(s) + 1) % len(pool)
        return pool[i] if pool[i] != s else pool[(i + 1) % len(pool)]

    def subject(self, split: str) -> str:
        """Fresh subject string, disjoint from all label strings and from exam subjects."""
        pool = self.sub_train if split == 'train' else self.sub_held
        i = self._sub_cursor.setdefault(split, 0)
        self._sub_cursor[split] = i + 1
        if i + 1 > len(pool):
            raise RuntimeError('fresh subject pool exhausted')
        return pool[i]

    @property
    def all_strings(self) -> set[str]:
        return (set(self.train) | set(self.held) | set(self.sub_train) | set(self.sub_held))


def build_fresh_rows(vocab: FreshVocab, forms, split: str, count: int) -> list[dict]:
    """Balanced minimal pairs with fresh labels; identical passage, only queried group changes."""
    rows = []
    for _ in range(count):
        b, c, s = vocab.triple(split)
        s2 = vocab.other_s(split, s)
        a = ENTITIES[len(rows) % len(ENTITIES)]
        passage = f'{a} is a young {b}. The {b} is a {c}. '
        for form in forms:
            stated = passage + form.format(c=c, s=s)
            for want, q in (('yes', s), ('no', s2)):
                text = f'{stated} {QUESTION.format(a=a, q=q)}\n{want}.'
                rows.append(make_doc(_fresh_id('fresh', split), text, split,
                                     f'fresh-label:{split}:v1'))
    return rows


def build_fresh_broken(vocab: FreshVocab, forms, split: str, count: int) -> list[dict]:
    """Third fact about a DIFFERENT fresh category; query its superfamily => no."""
    rows = []
    for _ in range(count):
        b1, c1, _ = vocab.triple(split)
        b2, c2, s2 = vocab.triple(split)
        for form in forms:
            a = ENTITIES[len(rows) % len(ENTITIES)]
            passage = f'{a} is a young {b1}. The {b1} is a {c1}. {form.format(c=c2, s=s2)}'
            text = f'{passage} {QUESTION.format(a=a, q=s2)}\nno.'
            rows.append(make_doc(_fresh_id('freshbroken', split), text, split,
                                 f'fresh-broken:{split}:v1'))
    return rows


def build_fresh_broken_pairs(vocab: FreshVocab, forms, split: str, count: int) -> list[dict]:
    """Balanced minimal pairs with a distractor chain: identical passage, only the queried
    group changes — the true chain (yes) vs the distractor chain (no)."""
    rows = []
    for i in range(count):
        b1, c1, s1 = vocab.triple(split)
        b2, c2, s2 = vocab.triple(split)
        if s2 == s1:
            continue
        a = ENTITIES[len(rows) % len(ENTITIES)]
        # Counterbalance fact order: a fixed order lets a recency shortcut solve the exam.
        order = i % 2
        for form in forms:
            true_fact = form.format(c=c1, s=s1)
            distractor = 'the ' + form.format(c=c2, s=s2)[4:]  # lowercase leading "The"
            facts = f'{true_fact} But {distractor}' if order == 0 else f'{distractor} But {true_fact}'
            passage = f'{a} is a young {b1}. The {b1} is a {c1}. {facts}'
            for want, q in (('yes', s1), ('no', s2)):
                text = f'{passage} {QUESTION.format(a=a, q=q)}\n{want}.'
                rows.append(make_doc(_fresh_id('brokenpair', split), text, split,
                                     f'fresh-broken-pair:{split}:v1:order{order}'))
    return rows


def build_binding_rows(vocab: FreshVocab, forms, split: str, count: int,
                       seed: int, tether: bool = False) -> list[dict]:
    """Two subjects, two competing chains; all four subject x group queries per passage.

    Arrangements: 'block' (complete chain per subject, order counterbalanced) and
    'interleaved' (facts alternated). Question order shuffled; yes/no balanced at each position.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        b1, c1, s1 = vocab.triple(split)
        b2, c2, s2 = vocab.triple(split)
        if s1 == s2:
            continue
        a1, a2 = vocab.subject(split), vocab.subject(split)
        form = forms[i % len(forms)]
        if tether:
            # Every step repeats the subject: the chain is explicitly bound to it.
            t1 = form.replace('The ', f"{a1}'s ", 1).format(c=c1, s=s1)
            t2 = form.replace('The ', f"{a2}'s ", 1).format(c=c2, s=s2)
            f1 = [f'{a1} is a young {b1}.', f"{a1}'s {b1} is a {c1}.", t1]
            f2 = [f'{a2} is a young {b2}.', f"{a2}'s {b2} is a {c2}.", t2]
        else:
            f1 = [f'{a1} is a young {b1}.', f'The {b1} is a {c1}.', form.format(c=c1, s=s1)]
            f2 = [f'{a2} is a young {b2}.', f'The {b2} is a {c2}.', form.format(c=c2, s=s2)]
        arrangement = 'block' if i % 2 == 0 else 'interleaved'
        flip = (i // 2) % 2 == 1
        if arrangement == 'block':
            facts = f2 + f1 if flip else f1 + f2
        else:
            # Reverse the interleaving too — otherwise the first subject is always first.
            facts = ([f2[0], f1[0], f2[1], f1[1], f2[2], f1[2]] if flip else
                     [f1[0], f2[0], f1[1], f2[1], f1[2], f2[2]])
        chain_order = 'a2first' if flip else 'a1first'
        passage = ' '.join(facts)
        base_queries = [(a1, s1, 'yes'), (a1, s2, 'no'), (a2, s1, 'no'), (a2, s2, 'yes')]
        # Fixed rotation set: across passages each question position gets 2 yes / 2 no,
        # and each position sees both subjects and both superfamilies. Random shuffling did
        # not guarantee this (preflight caught 81/99 at position 1).
        permutation = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))[i % 4]
        queries = [base_queries[k] for k in permutation]
        for pos, (q_a, q_s, want) in enumerate(queries):
            text = f'{passage} {QUESTION.format(a=q_a, q=q_s)}\n{want}.'
            rows.append(make_doc(_fresh_id('binding', split), text, split,
                                 f'binding:{split}:{arrangement}:{chain_order}:pos{pos}:{want}:v1'))
    return rows


def preflight_fresh(vocab: FreshVocab, tok: ByteBPE, rows: list[dict]) -> None:
    """Static contract check before any CPU spend (Rule 4)."""
    assert not (set(vocab.train) & set(vocab.held)), 'train/held string overlap'
    all_strings = set(vocab.train) | set(vocab.held)
    assert len(all_strings) == len(vocab.train) + len(vocab.held), 'duplicate generated label'
    for s in list(vocab.train[:8]) + list(vocab.held[:8]):
        assert len(s) == 6 and all(ch in string.ascii_lowercase for ch in s), 'label shape'
        assert tok.decode(tok.encode(s)) == s, 'label does not round-trip through frozen tokenizer'
    ids = [r['id'] for r in rows]
    assert len(ids) == len(set(ids)), 'duplicate record ids'
    yes = sum(r['text'].rstrip().endswith('yes.') for r in rows)
    no = sum(r['text'].rstrip().endswith('no.') for r in rows)
    assert yes and no, 'unbalanced labels'


def preflight_complete(train_vocab: FreshVocab, exam_vocab: FreshVocab, tok: ByteBPE,
                       train_rows: list[dict], broken_rows: list[dict],
                       sealed: list[dict], held: list[dict], held_same: list[dict],
                       broken_exam: list[dict]) -> None:
    """Complete-recipe contract check (COMPLETE_RECIPE_FRESH_PLAN.md), before CPU spend."""
    # templates
    assert len(COMPLETE_TRAIN_FORMS) == 8, 'need 8 trained templates'
    assert len(HELD_THIRD_FORMS) == 2, 'need 2 held-out templates'
    assert not (set(COMPLETE_TRAIN_FORMS) & set(HELD_THIRD_FORMS)), 'template overlap'
    def rendered(tmpl: str) -> re.Pattern:
        return re.compile(re.escape(tmpl).replace(r'\{c\}', r'\w+').replace(r'\{s\}', r'\w+'))
    for tmpl in COMPLETE_TRAIN_FORMS:
        pattern = rendered(tmpl)
        assert any(pattern.search(r['text']) for r in train_rows), f'trained template unused: {tmpl}'
        assert any(pattern.search(r['text']) for r in broken_rows), \
            f'broken-chain pairs lack template coverage: {tmpl}'
    for tmpl in HELD_THIRD_FORMS:
        pattern = rendered(tmpl)
        assert any(pattern.search(r['text']) for r in held), f'held template unused: {tmpl}'
    # label shape, round-trip over ALL labels, real frequency bound, disjoint pools
    train_labels = set(train_vocab.train) | set(train_vocab.held)
    exam_labels = set(exam_vocab.train) | set(exam_vocab.held)
    assert not (train_labels & exam_labels), 'train/exam label overlap'
    all_labels = train_labels | exam_labels
    assert all(len(s) == 6 and all(ch in string.ascii_lowercase for ch in s) for s in all_labels)
    for s in all_labels:
        assert tok.decode(tok.encode(s)) == s, f'label fails tokenizer round-trip: {s}'
    all_rows = train_rows + broken_rows + sealed + held + held_same + broken_exam
    # Count DISTINCT rows each label appears in (token repeats inside a row do not add new
    # memorization opportunities). Bound derives from the recipe: 8 templates x 2 answers,
    # with a label also serving as a hard negative once and appearing in broken pairs.
    usage: dict[str, set[str]] = {}
    for r in all_rows:
        for word in r['text'].split():
            word = word.strip('.,?')
            if word in all_labels:
                usage.setdefault(word, set()).add(r['id'])
    bound = len(COMPLETE_TRAIN_FORMS) * 6
    assert usage and max(len(v) for v in usage.values()) <= bound, \
        f'label row-usage bound exceeded: {max(len(v) for v in usage.values())} > {bound}'
    # balance and identical-passage pairs
    for name, rows in [('train', train_rows), ('sealed', sealed), ('held', held),
                       ('held_same', held_same)]:
        yes = sum(r['text'].rstrip().endswith('yes.') for r in rows)
        no = sum(r['text'].rstrip().endswith('no.') for r in rows)
        assert yes > 0 and no > 0, f'{name} must be balanced'
    for name, rows in [('broken', broken_rows), ('broken_exam', broken_exam)]:
        passages: dict[str, set[str]] = {}
        for r in rows:
            body, answer = r['text'].rsplit('\n', 1)
            passage = body.rsplit(' Is ', 1)[0]   # exclude the question, which differs per pair
            passages.setdefault(passage, set()).add(answer.strip())
        assert passages and all(v == {'yes.', 'no.'} for v in passages.values()), \
            f'{name}: positive/negative pairs do not share identical passages'
        orders = [r['family'].rsplit('order', 1)[-1] for r in rows]
        n0, n1 = orders.count('0'), orders.count('1')
        assert n0 > 0 and n1 > 0 and abs(n0 - n1) <= max(n0, n1) * 0.1, \
            f'{name}: fact order not counterbalanced ({n0}/{n1}) — recency shortcut possible'
    ids = [r['id'] for r in all_rows]
    assert len(ids) == len(set(ids)), 'duplicate record id across groups'


def preflight_binding(train_vocab: FreshVocab, exam_vocab: FreshVocab, tok: ByteBPE,
                      train_rows: list[dict], exam_rows: list[dict], sanity_rows: list[dict]) -> None:
    """Subject-binding contract check (SUBJECT_BINDING_DESIGN.md), before any CPU spend."""
    assert not (train_vocab.all_strings & exam_vocab.all_strings), 'train/exam string overlap'
    for s in train_vocab.all_strings | exam_vocab.all_strings:
        assert len(s) == 6 and all(ch in string.ascii_lowercase for ch in s), 'label shape'
        assert tok.decode(tok.encode(s)) == s, f'fails tokenizer round-trip: {s}'
    for name, rows in [('train', train_rows), ('exam', exam_rows)]:
        arrangements = [r['family'].split(':')[2] for r in rows]
        a0, a1 = arrangements.count('block'), arrangements.count('interleaved')
        assert a0 > 0 and a1 > 0 and abs(a0 - a1) <= max(a0, a1) * 0.1, \
            f'{name}: arrangements not balanced ({a0}/{a1})'
        for arr in ('block', 'interleaved'):
            sub = [r for r in rows if r['family'].split(':')[2] == arr]
            yes = sum(r['text'].rstrip().endswith('yes.') for r in sub)
            no = len(sub) - yes
            assert yes > 0 and no > 0 and abs(yes - no) <= max(yes, no) * 0.1, \
                f'{name}/{arr}: answers not balanced ({yes}/{no})'
        # chain order (a1first/a2first) must be counterbalanced within each arrangement
        for arr in ('block', 'interleaved'):
            sub = [r for r in rows if r['family'].split(':')[2] == arr]
            orders = [r['family'].split(':')[3] for r in sub]
            n0, n1 = orders.count('a1first'), orders.count('a2first')
            assert n0 > 0 and n1 > 0 and abs(n0 - n1) <= max(n0, n1) * 0.1, \
                f'{name}/{arr}: chain order not counterbalanced ({n0}/{n1})'
        # yes/no must be balanced at EVERY question position
        for pos in range(4):
            sub = [r for r in rows if r['family'].split(':')[4] == f'pos{pos}']
            yes = sum(r['text'].rstrip().endswith('yes.') for r in sub)
            no = len(sub) - yes
            assert yes > 0 and no > 0 and abs(yes - no) <= max(yes, no) * 0.1, \
                f'{name}: position {pos} answers not balanced ({yes}/{no})'
        # every passage must carry the exact four unique subject x group queries
        passages: dict[str, list[tuple[str, str, str]]] = {}
        qre = re.compile(r'Is (\w+) in the (\w+) group\?')
        for r in rows:
            body, ans = r['text'].rsplit('\n', 1)
            passage, qpart = body.rsplit(' Is ', 1)
            m = qre.search('Is ' + qpart)
            assert m, f'{name}: unparseable query'
            passages.setdefault(passage, []).append((m.group(1), m.group(2), ans.strip()))
        for passage, qs in passages.items():
            combos = {(a, s) for a, s, _ in qs}
            subjects = {a for a, _, _ in qs}; groups = {s for _, s, _ in qs}
            assert len(combos) == 4 and len(subjects) == 2 and len(groups) == 2, \
                f'{name}: passage lacks four unique subject x group queries'
            for subj in subjects:
                answers = [ans for a, _, ans in qs if a == subj]
                assert sorted(answers) == ['no.', 'yes.'], \
                    f'{name}: subject does not have exactly one yes and one no'
        # Binding rows use only trained templates; held-out templates belong to the `held` set.
        for tmpl in COMPLETE_TRAIN_FORMS:
            plain = re.compile(re.escape(tmpl).replace(r'\{c\}', r'\w+').replace(r'\{s\}', r'\w+'))
            tethered = re.compile(re.escape(tmpl.replace('The ', 'ZZZ ', 1))
                                  .replace('ZZZ', r"\w+'s")
                                  .replace(r'\{c\}', r'\w+').replace(r'\{s\}', r'\w+'))
            assert (any(plain.search(r['text']) for r in rows) or
                    any(tethered.search(r['text']) for r in rows)), \
                f'{name}: template unused: {tmpl}'
    ids = [r['id'] for r in train_rows + exam_rows + sanity_rows]
    assert len(ids) == len(set(ids)), 'duplicate record id'
    s_yes = sum(r['text'].rstrip().endswith('yes.') for r in sanity_rows)
    s_no = len(sanity_rows) - s_yes
    assert s_yes > 0 and s_no > 0, 'sanity rows must contain both answer classes'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=27182)
    ap.add_argument('--steps', type=int, default=2800)
    ap.add_argument('--out-base', required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--fresh', action='store_true',
                    help='fresh-label-per-step design (FRESH_LABEL_COMPOSITION_PLAN.md)')
    ap.add_argument('--complete', action='store_true',
                    help='complete-recipe design (COMPLETE_RECIPE_FRESH_PLAN.md): 8 templates, '
                         '2 held out, balanced broken-chain pairs, fresh labels')
    ap.add_argument('--binding', action='store_true',
                    help='subject-to-chain binding design (SUBJECT_BINDING_DESIGN.md): two subjects, '
                         'two competing chains, block/interleaved arrangements reported separately')
    ap.add_argument('--tether', action='store_true',
                    help='subject-tethered chain design (SUBJECT_TETHER_DESIGN.md): every chain step '
                         'repeats its subject; untethered control reported separately')
    args = ap.parse_args()
    out = Path(args.out_base) / ('smoke' if args.smoke else f'seed-{args.seed}')
    out.mkdir(parents=True, exist_ok=True)
    steps = 100 if args.smoke else args.steps

    parent = accepted(LEDGER)
    pstate = load(parent['checkpoint'], expected_sha256=parent['checkpoint_sha256'])
    if pstate['weights_sha256'] != parent['weights_sha256']:
        raise SystemExit('parent is not the accepted student')

    tok = ByteBPE.load(TOK)
    binding_exam, sanity, binding_train, untethered_exam = [], [], [], []
    if args.tether:
        exam_vocab = FreshVocab(EXAM_SEED)  # frozen subjects AND labels
        train_vocab = FreshVocab(args.seed, exclude=exam_vocab.all_strings)
        binding_train = build_binding_rows(train_vocab, COMPLETE_TRAIN_FORMS, 'train',
                                           count=180, seed=args.seed, tether=True)
        train_new = binding_train
        broken = build_fresh_broken_pairs(train_vocab, COMPLETE_TRAIN_FORMS, 'train', count=100)
        binding_exam = build_binding_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development',
                                          count=60, seed=EXAM_SEED, tether=True)
        # Mechanism control: identical strings/format except the subject tether is absent.
        untethered_exam = build_binding_rows(FreshVocab(EXAM_SEED), COMPLETE_TRAIN_FORMS,
                                             'development', count=60, seed=EXAM_SEED, tether=False)
        sanity = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development', count=20)
        sealed = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'sealed', count=30)
        held = build_fresh_rows(exam_vocab, HELD_THIRD_FORMS, 'development', count=20)
        held_same_form = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development', count=20)
        broken_exam = build_fresh_broken_pairs(exam_vocab, COMPLETE_TRAIN_FORMS,
                                               'development', count=30)
        preflight_binding(train_vocab, exam_vocab, tok, binding_train, binding_exam, sanity)
        preflight_binding(train_vocab, exam_vocab, tok, binding_train, untethered_exam, sanity)
        print('tether preflight OK', flush=True)
    elif args.binding:
        # Two subjects + two competing chains; block/interleaved arrangements, shuffled questions.
        exam_vocab = FreshVocab(EXAM_SEED)  # frozen subjects AND labels across training seeds
        train_vocab = FreshVocab(args.seed, exclude=exam_vocab.all_strings)
        plain_train = build_fresh_rows(train_vocab, COMPLETE_TRAIN_FORMS, 'train', count=120)
        binding_train = build_binding_rows(train_vocab, COMPLETE_TRAIN_FORMS, 'train',
                                           count=180, seed=args.seed)
        train_new = plain_train + binding_train
        broken = build_fresh_broken_pairs(train_vocab, COMPLETE_TRAIN_FORMS, 'train', count=100)
        binding_exam = build_binding_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development',
                                          count=60, seed=EXAM_SEED)
        sanity = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development', count=20)
        sealed = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'sealed', count=30)
        held = build_fresh_rows(exam_vocab, HELD_THIRD_FORMS, 'development', count=20)
        held_same_form = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development', count=20)
        broken_exam = build_fresh_broken_pairs(exam_vocab, COMPLETE_TRAIN_FORMS,
                                               'development', count=30)
        preflight_binding(train_vocab, exam_vocab, tok, binding_train, binding_exam, sanity)
        for tmpl in HELD_THIRD_FORMS:
            pattern = re.compile(re.escape(tmpl).replace(r'\{c\}', r'\w+').replace(r'\{s\}', r'\w+'))
            assert any(pattern.search(r['text']) for r in held), f'held template unused: {tmpl}'
        print('binding preflight OK', flush=True)
    elif args.complete:
        # Complete recipe in one pass: fresh labels + 8 trained templates (2 held out)
        # + balanced broken-chain minimal pairs. Do NOT reuse build_fresh_broken (no-only).
        exam_vocab = FreshVocab(EXAM_SEED)  # frozen across ALL training seeds
        train_vocab = FreshVocab(args.seed,
                                 exclude=set(exam_vocab.train) | set(exam_vocab.held))
        train_new = build_fresh_rows(train_vocab, COMPLETE_TRAIN_FORMS, 'train', count=270)
        broken = build_fresh_broken_pairs(train_vocab, COMPLETE_TRAIN_FORMS, 'train', count=150)
        sealed = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'sealed', count=30)
        held = build_fresh_rows(exam_vocab, HELD_THIRD_FORMS, 'development', count=20)
        held_same_form = build_fresh_rows(exam_vocab, COMPLETE_TRAIN_FORMS, 'development', count=20)
        broken_exam = build_fresh_broken_pairs(exam_vocab, COMPLETE_TRAIN_FORMS,
                                               'development', count=30)
        preflight_complete(train_vocab, exam_vocab, tok, train_new, broken,
                           sealed, held, held_same_form, broken_exam)
        print('complete-recipe preflight OK', flush=True)
    elif args.fresh:
        # Fresh labels every step; exam labels are frozen by EXAM_SEED across all training seeds.
        exam_vocab = FreshVocab(EXAM_SEED)  # frozen across ALL training seeds
        train_vocab = FreshVocab(args.seed,
                                 exclude=set(exam_vocab.train) | set(exam_vocab.held))
        train_new = build_fresh_rows(train_vocab, TRAIN_THIRD_FORMS, 'train', count=360)
        broken = build_fresh_broken(train_vocab, TRAIN_THIRD_FORMS, 'train', count=200)
        sealed = build_fresh_rows(exam_vocab, TRAIN_THIRD_FORMS, 'sealed', count=30)
        held = build_fresh_rows(exam_vocab, HELD_THIRD_FORMS, 'development', count=20)
        held_same_form = build_fresh_rows(exam_vocab, TRAIN_THIRD_FORMS, 'development', count=20)
        broken_exam = build_fresh_broken(exam_vocab, TRAIN_THIRD_FORMS, 'development', count=30)
        preflight_fresh(train_vocab, tok, train_new + broken)
        preflight_fresh(exam_vocab, tok, sealed + held + held_same_form + broken_exam)
        print('fresh-label preflight OK', flush=True)
    else:
        # Fixed-vocabulary design (retracted as a failure; kept for reproducibility).
        train_new = build_rows(TRAIN_TRIPLES, TRAIN_THIRD_FORMS, 'train', args.seed, count=2400)
        sealed = build_rows(HELD_TRIPLES, TRAIN_THIRD_FORMS, 'sealed', EXAM_SEED, count=120)
        held = build_rows(HELD_TRIPLES, HELD_THIRD_FORMS, 'development', EXAM_SEED, count=80)
        held_same_form = build_rows(HELD_TRIPLES, TRAIN_THIRD_FORMS, 'development', EXAM_SEED, count=80)
        broken = build_broken(TRAIN_TRIPLES, TRAIN_THIRD_FORMS, 'train', args.seed, count=1200)
        broken_exam = build_broken(HELD_TRIPLES, TRAIN_THIRD_FORMS, 'development', EXAM_SEED, count=60)
    # retention exams: all prior accepted skills (coverage contract)
    hop2_exam = build_2hop_rows(SEALED_NONCE, HOP2_FORMS, 'development', EXAM_SEED, count=80)
    cat_exam = build_category_rows(SEALED_NONCE, CAT_FORMS, 'development', EXAM_SEED, count=80)
    all_pairs = [(a, b) for a in SN for b in SN if a != b]; random.Random(606).shuffle(all_pairs)
    patient_exam = make_patient_rows([random.Random(606).sample(SN, 2) for _ in range(60)], 'development')
    abstain_exam = rg.abstain_exam_rows(SN, 60, 'development', 'nl_ab', 707)
    twofact_exam = nf.build_mirrored(make_twofact_items(EXAM_SEED + 9, 60), 'development')
    agent_exam = role_rows(all_pairs[800:830], 'development', agent_only=True)
    fact_exam = fact_rows([(s, p, f) for s in sorted({w for ws in THEMES.values() for w in ws})
                           for p in PURPOSES for f in range(len(CF))][1800:1860], 'development')

    rng = random.Random(args.seed)
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    cued = [r for p in PRIOR_EXAMS.values() for r in read_jsonl(p.parent / 'train.jsonl')]
    early = []
    for p in EARLY_TRAIN_SETS:
        s = read_jsonl(p); rng.shuffle(s); early.extend(s[:1500 // len(EARLY_TRAIN_SETS)])
    comb = [(a, b) for a in vocab for b in vocab if a != b]; rng.shuffle(comb)
    triples = [(t, a, b, c) for t, ws in THEMES.items() for a in ws for b in ws for c in ws]; rng.shuffle(triples)
    singles = [(s, p, f) for s in vocab for p in PURPOSES for f in range(len(CF))]; rng.shuffle(singles)
    abst = []
    arng = random.Random(args.seed + 11)
    while len(abst) < 3000:                       # proven 3000 anti-regression rows
        a, b, z = arng.sample(SN, 3); abst.append((a, b, z, 0, 0))
    rehearsal = (cued + cue_free_variant(cued, 'train') + early + greeting_rows(NAMES_TRAIN, 'train')
                 + role_rows(all_pairs[:300], 'train') + word_class_rows(all_pairs[:20], 'train')
                 + transform_rows(all_pairs[:200], 'train') + construction_rows(comb[:400], 'train')
                 + paragraph_rows(triples[:400], 'train') + fact_rows(singles[:500], 'train')
                 + nf.build_contrast(make_twofact_items(args.seed + 10, 2000), 'train')
                 + rg.abstain_contrast_rows(abst, 'train', 'nl_uac')
                 + build_3hop_rows(TRAIN_NONCE, TRAIN_THIRD, 'train', args.seed, count=1500)
                 + build_2hop_rows(TRAIN_NONCE, HOP2_FORMS, 'train', args.seed, count=3000)
                 + build_category_rows(TRAIN_NONCE, CAT_FORMS, 'train', args.seed, count=1200))

    retention_rows = load_prior_records(pstate)
    retention_ids = tuple(sorted({i for i, h, s in pstate['sources']['receipts'] if s == 'development'}))
    records, seen_ids, seen_text = [], set(), set()
    for r in retention_rows + rehearsal + train_new + broken + cat_exam:
        key = ' '.join(r['text'].casefold().split())
        if r['id'] in seen_ids or key in seen_text:
            continue
        seen_ids.add(r['id']); seen_text.add(key); records.append(r)
    training_ids = tuple(r['id'] for r in rehearsal + train_new + broken if r['id'] in seen_ids)
    dev_ids = tuple(r['id'] for r in sealed + held + held_same_form + binding_exam
                    + untethered_exam + sanity if r['id'] in seen_ids)
    origin = {**pstate, 'replay_ids': (), 'retention_ids': tuple(i for i in retention_ids if i in seen_ids),
              'parent': {'sha256': parent['checkpoint_sha256'], 'weights_sha256': parent['weights_sha256'],
                         'lesson_id': parent['lesson_id'], 'path': parent['checkpoint']}}
    opts = LanguageOptions(total_steps=steps, sequence_length=64, batch_size=8,
                           learning_rate=1.5e-4, eval_every=max(250, steps // 5),
                           profile='foundation', stages=('letters', 'sentences'),
                           lesson_id='V2/comprehension/novel-label-composition',
                           training_ids=training_ids, development_ids=dev_ids,
                           answer_masked=True, allow_new_sources_with_frozen_tokenizer=True,
                           max_runtime_seconds=3600.0)
    t0 = time.time()
    report = train(records, tok, out, opts, _continuation=origin)
    wall = round(time.time() - t0, 2)
    state = load(report['checkpoint'])
    model, tokenizer = restore_model(state), tokenizer_from_state(state)
    scores = {
        'sealed_novel': detailed_exam(model, tokenizer, sealed),
        'held_novel': detailed_exam(model, tokenizer, held),
        'held_novel_sameform': detailed_exam(model, tokenizer, held_same_form),
        'broken_novel': detailed_exam(model, tokenizer, broken_exam),
        'twohop': detailed_exam(model, tokenizer, hop2_exam),
        'category': detailed_exam(model, tokenizer, cat_exam),
        'agent': detailed_exam(model, tokenizer, agent_exam),
        'patient': detailed_exam(model, tokenizer, patient_exam),
        'twofact': detailed_exam(model, tokenizer, twofact_exam),
        'abstain': detailed_exam(model, tokenizer, abstain_exam),
        'facts': detailed_exam(model, tokenizer, fact_exam),
    }
    if args.binding or args.tether:
        scores['binding'] = detailed_exam(model, tokenizer, binding_exam)
        scores['sanity'] = detailed_exam(model, tokenizer, sanity)
        if args.tether:
            scores['untethered_control'] = detailed_exam(model, tokenizer, untethered_exam)
    prior_win = windows(retention_rows, tok, 64, split='development')
    before = next_token_metrics(restore_model(load(parent['checkpoint'])), prior_win)['loss']
    after = next_token_metrics(model, prior_win)['loss']
    checks = {
        'sealed>=0.95': scores['sealed_novel']['exact_accuracy'] >= 0.95,
        'sealed_yes>=0.95': scores['sealed_novel']['yes_recall'] >= 0.95,
        'sealed_no>=0.95': scores['sealed_novel']['no_recall'] >= 0.95,
        'held_novel>=0.90': scores['held_novel']['exact_accuracy'] >= 0.90,
        'held_novel_sameform>=0.90': scores['held_novel_sameform']['exact_accuracy'] >= 0.90,
        'broken>=0.90': scores['broken_novel']['exact_accuracy'] >= 0.90,
        'termination': all(v['termination_rate'] >= 1.0 for v in scores.values()),
        **{f'ret_{k}>=0.95': scores[k]['exact_accuracy'] >= 0.95
           for k in ['twohop', 'category', 'agent', 'patient', 'twofact', 'abstain', 'facts']},
        'letter<=0.40': (after - before) <= 0.40,
    }
    if args.binding or args.tether:
        checks['binding>=0.90'] = scores['binding']['exact_accuracy'] >= 0.90
        checks['binding_yes>=0.95'] = scores['binding']['yes_recall'] >= 0.95
        checks['binding_no>=0.95'] = scores['binding']['no_recall'] >= 0.95
        checks['sanity>=0.95'] = scores['sanity']['exact_accuracy'] >= 0.95
    passed = all(checks.values())
    result = {'lesson_id': ('V2/comprehension/subject-tether' if args.tether else
                            'V2/comprehension/subject-binding' if args.binding
                            else 'V2/comprehension/novel-label-composition'), 'seed': args.seed,
              'steps': steps, 'wall_time_sec': wall, 'passed': passed,
              'failed_gates': [k for k, v in checks.items() if not v],
              'scores': {k: {'n': v['n'], 'acc': v['exact_accuracy'], 'yes_rec': v['yes_recall'],
                             'no_rec': v['no_recall'], 'term': v['termination_rate']}
                         for k, v in scores.items()},
              'letter_loss_before': before, 'letter_loss_after': after,
              'weights': state['weights_sha256'], 'checkpoint': str(report['checkpoint'])}
    if args.binding or args.tether:
        # Review requirement: report block and interleaved arrangements SEPARATELY,
        # so an aggregate cannot hide a positional shortcut.
        by_arrangement = {}
        for arr in ('block', 'interleaved'):
            subset = [r for r in binding_exam if r['family'].split(':')[2] == arr]
            sc = detailed_exam(model, tokenizer, subset)
            by_arrangement[arr] = {'n': sc['n'], 'acc': sc['exact_accuracy'],
                                   'yes_rec': sc['yes_recall'], 'no_rec': sc['no_recall']}
        result['binding_by_arrangement'] = by_arrangement
        # Review requirement: also report by question position and chain order.
        for label, idx in (('binding_by_position', 4), ('binding_by_chain_order', 3)):
            groups: dict[str, list[dict]] = {}
            for r in binding_exam:
                groups.setdefault(r['family'].split(':')[idx], []).append(r)
            result[label] = {}
            for key, subset in sorted(groups.items()):
                sc = detailed_exam(model, tokenizer, subset)
                result[label][key] = {'n': sc['n'], 'acc': sc['exact_accuracy'],
                                      'yes_rec': sc['yes_recall'], 'no_rec': sc['no_recall']}
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Status: {'PASSED' if passed else 'FAILED'} | failed={result['failed_gates']} | "
          f"sealed={scores['sealed_novel']['exact_accuracy']} "
          f"held={scores['held_novel']['exact_accuracy']} "
          f"held_sameform={scores['held_novel_sameform']['exact_accuracy']} | "
          f"ret_twohop={scores['twohop']['exact_accuracy']} "
          f"ret_cat={scores['category']['exact_accuracy']}", flush=True)


if __name__ == '__main__':
    main()
