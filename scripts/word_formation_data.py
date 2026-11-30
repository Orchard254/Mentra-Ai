"""Build the productively-taught derivational morphology dataset.

Produces rights-checked, split-disjoint JSONL lesson records under
datasets/curricula/word_formation/. No training, no model or checkpoint change.
Design: research/PRODUCTIVE_WORD_FORMATION_PLAN.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'datasets/curricula/word_formation'
CONSENT = 'Owner-authorized original deterministic morphology exercises 2026-11-30.'
LICENSE = 'owner-authorized'
VERSION = '1.0.0'
SCHEMA = 'mentra-word-formation-v1'
STAGE = 'sentences'

# Root sets are fixed here, before any item is generated or measured.
TRAIN_ROOTS = ('teach', 'farm', 'paint', 'cook', 'clean', 'drive', 'write', 'sing',
               'walk', 'work', 'play', 'help', 'guard', 'mend', 'milk', 'sail')
DEV_ROOTS = ('dance', 'garden', 'travel', 'listen', 'speak', 'learn', 'manage')
HELDOUT_ROOTS = ('build', 'explore', 'design')
INVENTED_ROOTS = ('zim', 'vok', 'gep', 'paf', 'tek', 'mit', 'rol', 'dap')
LIMIT_TRAIN_ROOTS = ('seem', 'happen', 'belong', 'consist')
LIMIT_HELDOUT_ROOTS = ('exist', 'remain')
LIMIT_STEMS = set(LIMIT_TRAIN_ROOTS + LIMIT_HELDOUT_ROOTS)


def derived(root: str) -> str:
    """English agent-noun rule for this lesson: final silent e drops before -er."""
    if root in LIMIT_STEMS:
        return root
    return root[:-1] + 'er' if root.endswith('e') else root + 'er'


ROOT_LESSON = (
    ('{r} is a doing word.', 'Is {r} a doing word?'),
    ('To {r} means to {r}.', 'Does to {r} mean to {r}?'),
    ('The word {r} names an action.', 'Does the word {r} name an action?'),
    ('We use {r} when we {r}.', 'Do we use {r} when we {r}?'),
    ('A person can {r}.', 'Can a person {r}?'),
    ('The action is to {r}.', 'Is the action to {r}?'),
)
FORMATION = (
    ('{r} plus er becomes {f}.', 'Does {r} plus er become {f}?'),
    ('Add er to {r} and we get {f}.', 'If we add er to {r}, do we get {f}?'),
    ('The word {f} is made from {r} and er.', 'Is {f} made from {r} and er?'),
    ('{f} begins with the word {r}.', 'Does {f} begin with {r}?'),
    ('The suffix er is added to {r}.', 'Is the suffix er added to {r}?'),
    ('From {r} we form {f}.', 'From {r}, do we form {f}?'),
)
CONTEXT = (
    ('A {f} is a person who {r}s.', 'Is a {f} a person who {r}s?'),
    ('The {f} likes to {r}.', 'Does the {f} like to {r}?'),
    ('We call someone who {r}s a {f}.', 'Do we call someone who {r}s a {f}?'),
    ('A {f} does the {r} work.', 'Does a {f} do the {r} work?'),
    ('The {f} is a person, not an object.', 'Is the {f} a person?'),
    ('Someone who {r}s is a {f}.', 'Is someone who {r}s a {f}?'),
)
CONTRAST = (
    ('A {f} is a person. A {r} is an action.', 'Is a {f} a person?'),
    ('The word {f}s means more than one {f}.', 'Does {f}s mean more than one {f}?'),
    ('Only a person who {r}s is called a {f}.', 'Is a table called a {f}?'),
    ('A {f} is not the same thing as {r}.', 'Is a {f} the same as {r}?'),
    ('To {r} is an action; a {f} is a person.', 'Is to {r} a person?'),
    ('We do not add every suffix to every word like {f}.',
     'Do we add every suffix to a word like {f}?'),
)
LIMITS = (
    ('The word {r} stays a doing word.', 'Does {r} stay a doing word?'),
    ('The word {r}er is not a person noun here.', 'Is {r}er not a person noun here?'),
    ('The word {r} does not take er to name a person.', 'Does {r} not take er to name a person?'),
    ('The word {r} names an action rather than a person.',
     'Does {r} name an action rather than a person?'),
    ('A person who {r}s is not called a {r}er.',
     'Is a person who {r}s not called a {r}er?'),
    ('The suffix er is not added to {r} in ordinary English.',
     'Is er not added to {r} in ordinary English?'),
)
COMPONENTS = {'root': ROOT_LESSON, 'formation': FORMATION,
              'context': CONTEXT, 'contrast': CONTRAST, 'limits': LIMITS}


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': f'datasets/curricula/word_formation/{split}.jsonl',
        'approved': True, 'family_id': family, 'component': component,
    }


FALSE_QUESTIONS = {
    'root': [
        ('The word {r} is not a person; it names an action.', 'Is {r} a person?'),
        ('To {r} does not mean to sleep.', 'Does to {r} mean to sleep?'),
        ('The word {r} does not name an object.', 'Does the word {r} name an object?'),
        ('We do not use {r} only when we sleep.', 'Do we use {r} only when we sleep?'),
        ('A stone cannot {r}.', 'Can a stone {r}?'),
        ('The action is to sleep, not to {r}.', 'Is the action to {r}?'),
    ],
    'formation': [
        ('Adding ing to {r} does not make {f}.', 'Does adding ing to {r} make {f}?'),
        ('Adding on to {r} does not make {f}.', 'If we add on to {r}, do we get {f}?'),
        ('The word {f} is not made from {r} and on.', 'Is {f} made from {r} and on?'),
        ('The word {f} does not begin with ing.', 'Does {f} begin with ing?'),
        ('The suffix er is not a prefix added to {r}.', 'Is the prefix er added to {r}?'),
        ('From ing we do not form {f}.', 'From ing, do we form {f}?'),
    ],
    'context': [
        ('A {f} is not an object; it names a person.', 'Is a {f} an object?'),
        ('The {f} does not work at all.', 'Does the {f} work at all?'),
        ('We do not call a table that {r}s a {f}.', 'Do we call a table that {r}s a {f}?'),
        ('The {f} is a person, not a thing.', 'Is the {f} a thing?'),
        ('Someone who sleeps is not a {f}.', 'Is someone who sleeps a {f}?'),
        ('A {f} does not name an action itself.', 'Does a {f} name an action itself?'),
    ],
    'contrast': [
        ('A {f} does not name the action itself.', 'Does a {f} name the action itself?'),
        ('A {f} is not the same thing as {r}.', 'Is a {f} the same as {r}?'),
        ('We do not add every suffix to every word like {f}.',
         'Do we add every suffix to a word like {f}?'),
        ('The word {f}s does not mean one {f}.', 'Does {f}s mean one {f}?'),
        ('Only a table called a {f} cannot {r}.', 'Is a table called a {f}?'),
        ('The word {r} is not a person who {r}s.', 'Is the word {r} a person who {r}s?'),
    ],
    'limits': [
        ('The word {r} forms a person noun with er.', 'Does {r} form a person noun with er?'),
        ('We do say {r}er for a person who {r}s.', 'Do we say {r}er for a person who {r}s?'),
        ('Every doing word, including {r}, takes er to name a person.',
         'Does every doing word, including {r}, take er to name a person?'),
        ('The word {r} names the person who does it.', 'Does {r} name the person who does it?'),
        ('A person who {r}s is always called a {r}er.',
         'Is a person who {r}s always called a {r}er?'),
        ('The suffix er is added to {r} in ordinary English.',
         'Is er added to {r} in ordinary English?'),
    ],
}


def build_rows(roots, split: str, component: str) -> list[dict]:
    template_key = component.replace('_invented', '')
    templates = COMPONENTS[template_key]
    false_variants = FALSE_QUESTIONS[template_key]
    rows = []
    for index, root in enumerate(roots):
        values = {'r': root, 'f': derived(root)}
        for variant, (statement, question) in enumerate(templates):
            yes_text = f'{statement.format(**values)} {question.format(**values)}\nyes.'
            rows.append(make_doc(f'wf-{split}-{component}-{index:03d}-{variant:02d}-y',
                                 yes_text, split, component, f'root:{root}'))
            false_statement, false_question = false_variants[variant % len(false_variants)]
            no_text = (f'{false_statement.format(**values)} '
                       f'{false_question.format(**values)}\nno.')
            rows.append(make_doc(f'wf-{split}-{component}-{index:03d}-{variant:02d}-n',
                                 no_text, split, component, f'root:{root}'))
    return rows


def build_all() -> dict[str, list[dict]]:
    planned = {'train': TRAIN_ROOTS, 'development': DEV_ROOTS, 'heldout': HELDOUT_ROOTS,
               'invented': INVENTED_ROOTS}
    names = {'train': 'train', 'development': 'development',
             'heldout': 'sealed', 'invented': 'sealed'}
    out: dict[str, list[dict]] = {'train': [], 'development': [], 'sealed': []}
    for split, roots in planned.items():
        target = names[split]
        for component in COMPONENTS:
            if component == 'limits':
                continue
            name = component if split != 'invented' else f'{component}_invented'
            out[target].extend(build_rows(roots, target, name))
    out['train'].extend(build_rows(LIMIT_TRAIN_ROOTS, 'train', 'limits'))
    out['sealed'].extend(build_rows(LIMIT_HELDOUT_ROOTS, 'sealed', 'limits'))
    for rows in out.values():
        seen, unique = set(), []
        for row in rows:
            key = ' '.join(row['text'].casefold().split())
            if key in seen:
                continue
            seen.add(key)
            unique.append(row)
        rows[:] = unique
    return out


def write() -> dict[str, int]:
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, rows in build_all().items():
        path = OUT / f'{split}.jsonl'
        path.write_text('\n'.join(json.dumps(row, sort_keys=True) for row in rows) + '\n',
                        encoding='utf-8')
        counts[split] = len(rows)
    return counts


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))
