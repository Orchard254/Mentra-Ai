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
SCHEMA = 'mentra-word-formation-v2'
STAGE = 'sentences'

# Roots are fixed before generation. Unambiguous -er agent nouns only.
TRAIN_ROOTS = ('teach', 'farm', 'paint', 'drive', 'write', 'sing', 'walk', 'work',
               'play', 'help', 'guard', 'mend', 'bake', 'ride', 'talk', 'read')
DEV_ROOTS = ('smile', 'sleep', 'watch', 'catch', 'listen', 'wait', 'wander')
HELDOUT_ROOTS = ('build', 'explore', 'design')
INVENTED_ROOTS = ('zim', 'vok', 'gep', 'paf', 'tek', 'mit', 'rol', 'dap')
LIMIT_TRAIN_ROOTS = ('seem', 'happen', 'belong', 'consist')
LIMIT_HELDOUT_ROOTS = ('exist', 'remain')
LIMIT_STEMS = set(LIMIT_TRAIN_ROOTS + LIMIT_HELDOUT_ROOTS)

# Explicit meanings replace the earlier tautologies ('to teach means to teach').
MEANINGS = {
    'teach': 'help someone learn', 'farm': 'grow crops or raise animals',
    'paint': 'put colour on a surface', 'drive': 'control and move a vehicle',
    'write': 'make words with a pen or keyboard', 'sing': 'make music with the voice',
    'walk': 'move on foot', 'work': 'do tasks to achieve something',
    'play': 'do something for fun', 'help': 'make something easier for someone',
    'guard': 'keep something safe', 'mend': 'repair something broken',
    'bake': 'cook food with dry heat', 'ride': 'travel on a horse or bicycle',
    'talk': 'speak with someone', 'read': 'understand written words',
    'smile': 'make a happy face', 'sleep': 'rest with eyes closed',
    'watch': 'observe something', 'catch': 'take hold of something moving',
    'listen': 'pay attention to a sound', 'wait': 'stay until something happens',
    'wander': 'walk without a fixed route', 'build': 'make something by putting parts together',
    'explore': 'travel around a place to learn about it',
    'design': 'plan how something will look or work',
    'zim': 'spin a small wheel quickly', 'vok': 'call out a short greeting',
    'gep': 'press two things together', 'paf': 'tap a surface lightly',
    'tek': 'hold something carefully', 'mit': 'send a short message',
    'rol': 'roll a ball gently', 'dap': 'mark a spot with a dot',
    'seem': 'appear to be', 'happen': 'take place', 'belong': 'be a member of',
    'consist': 'be made of parts', 'exist': 'be real', 'remain': 'stay in the same place',
}


def derived(root: str) -> str:
    """Agent-noun rule: final silent e drops before -er; limits do not form one."""
    if root in LIMIT_STEMS:
        return root
    return root[:-1] + 'er' if root.endswith('e') else root + 'er'


# Explicit gerund forms avoid automatic inflections such as 'planing' or
# 'growing crops or raise animals'. Every root has a checked phrase here.
ING = {
    'teach': 'helping someone learn', 'farm': 'growing crops or raising animals',
    'paint': 'putting colour on a surface', 'drive': 'controlling a vehicle',
    'write': 'making words with a pen or keyboard', 'sing': 'making music with the voice',
    'walk': 'moving on foot', 'work': 'doing tasks to achieve something',
    'play': 'doing something for fun', 'help': 'making something easier for someone',
    'guard': 'keeping something safe', 'mend': 'repairing something broken',
    'bake': 'cooking food with dry heat', 'ride': 'travelling on a horse or bicycle',
    'talk': 'speaking with someone', 'read': 'understanding written words',
    'smile': 'making a happy face', 'sleep': 'resting with eyes closed',
    'watch': 'observing something', 'catch': 'taking hold of something moving',
    'listen': 'paying attention to a sound', 'wait': 'staying until something happens',
    'wander': 'walking without a fixed route', 'build': 'making something from parts',
    'explore': 'travelling around a place to learn about it',
    'design': 'planning how something will look or work',
    'zim': 'spinning a small wheel quickly', 'vok': 'calling out a short greeting',
    'gep': 'pressing two things together', 'paf': 'tapping a surface lightly',
    'tek': 'holding something carefully', 'mit': 'sending a short message',
    'rol': 'rolling a ball gently', 'dap': 'marking a spot with a dot',
    'seem': 'appearing to be', 'happen': 'taking place', 'belong': 'being a member of',
    'consist': 'being made of parts', 'exist': 'being real', 'remain': 'staying in place',
}


def gerund(root: str) -> str:
    return ING[root]


def verb(root: str) -> str:
    """Third-person verb form: -es after ch/sh/s/x/z, otherwise -s."""
    if root.endswith(('ch', 'sh', 's', 'x', 'z')):
        return root + 'es'
    return root + 's'


ROOT_LESSON = (
    ('To {r} means to {m}.', 'Does to {r} mean to {m}?'),
    ('The word {r} names the action of {g}.', 'Does {r} name the action of {g}?'),
    ('When you {r}, you {m}.', 'When you {r}, do you {m}?'),
    ('A person who wants to {m} will {r}.', 'Will a person who wants to {m} {r}?'),
    ('The action of {g} is called {r}.', 'Is the action of {g} called {r}?'),
    ('To {r} is to {m}, not to sleep.', 'Is to {r} to {m}, or to sleep?'),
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
    ('The {f} is known for {g}.', 'Is the {f} known for {g}?'),
    ('The {f} likes to {r}.', 'Does the {f} like to {r}?'),
    ('We call someone who {v} a {f}.', 'Do we call someone who {v} a {f}?'),
    ('A {f} is a person who {v}.', 'Is a {f} a person who {v}?'),
    ('The {f} is a person, not an object.', 'Is the {f} a person?'),
    ('Someone who {v} is a {f}.', 'Is someone who {v} a {f}?'),
)
CONTRAST = (
    ('A {f} is a person. {r} is an action.', 'Is a {f} a person?'),
    ('The word {f}s means more than one {f}.', 'Does {f}s mean more than one {f}?'),
    ('Only a person who {v} is called a {f}.', 'Is a table called a {f}?'),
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
    ('A person who {v} is not called a {r}er.', 'Is a person who {v} not called a {r}er?'),
    ('The suffix er is not added to {r} in ordinary English.',
     'Is er not added to {r} in ordinary English?'),
)
COMPONENTS = {'root': ROOT_LESSON, 'formation': FORMATION,
              'context': CONTEXT, 'contrast': CONTRAST, 'limits': LIMITS}

# APPROVED_TEMPLATES is built after FALSE_QUESTIONS is defined below.


def natural(text: str) -> str:
    """Capitalise sentence starts without altering the derivation answer."""
    result = list(text)
    capitalise = True
    for index, char in enumerate(result):
        if capitalise and char.isalpha():
            result[index] = char.upper()
            capitalise = False
        if char in '.?!\n':
            capitalise = True
    return ''.join(result)


def make_doc(ident: str, text: str, split: str, component: str, family: str) -> dict:
    return {
        'id': ident, 'text': text, 'license': LICENSE, 'consent': CONSENT,
        'provenance': SCHEMA, 'sha256': hashlib.sha256(text.encode()).hexdigest(),
        'language': 'en', 'stage': STAGE, 'split': split,
        'family': f'{family}:{split}', 'template_family': f'{component}:{split}',
        'version': VERSION, 'storage_location': f'datasets/curricula/word_formation/{split}.jsonl',
        'approved': True, 'answer_prefix': '', 'family_id': family, 'component': component,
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
        ('We do not call a table that {v} a {f}.', 'Do we call a table that {v} a {f}?'),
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
        ('The word {r} is not a person who {v}.', 'Is the word {r} a person who {v}?'),
    ],
    'limits': [
        ('The word {r} forms a person noun with er.', 'Does {r} form a person noun with er?'),
        ('We do say {r}er for a person who {v}.', 'Do we say {r}er for a person who {v}?'),
        ('Every doing word, including {r}, takes er to name a person.',
         'Does every doing word, including {r}, take er to name a person?'),
        ('The word {r} names the person who does it.', 'Does {r} name the person who does it?'),
        ('A person who {v} is always called a {r}er.', 'Is a person who {v} always called a {r}er?'),
        ('The suffix er is added to {r} in ordinary English.',
         'Is er added to {r} in ordinary English?'),
    ],
}


APPROVED_TEMPLATES = {(s, q) for templates in COMPONENTS.values() for s, q in templates}
APPROVED_TEMPLATES |= {(s, q) for variants in FALSE_QUESTIONS.values() for s, q in variants}


def build_rows(roots, split: str, component: str) -> list[dict]:
    template_key = component.replace('_invented', '')
    templates = COMPONENTS[template_key]
    false_variants = FALSE_QUESTIONS[template_key]
    rows = []
    for index, root in enumerate(roots):
        values = {'r': root, 'f': derived(root), 'm': MEANINGS[root],
                  'g': gerund(root), 'v': verb(root)}
        for variant, (statement, question) in enumerate(templates):
            yes_text = natural(f'{statement.format(**values)} {question.format(**values)}') + '\nyes.'
            rows.append(make_doc(f'wf-{split}-{component}-{index:03d}-{variant:02d}-y',
                                 yes_text, split, component, f'root:{root}'))
            false_statement, false_question = false_variants[variant % len(false_variants)]
            no_text = natural(f'{false_statement.format(**values)} '
                              f'{false_question.format(**values)}') + '\nno.'
            rows.append(make_doc(f'wf-{split}-{component}-{index:03d}-{variant:02d}-n',
                                 no_text, split, component, f'root:{root}'))
    return rows


GENERATION_PROMPTS = (
    'Root: {r}\nSuffix: -er\nMeaning of suffix: a person who performs the action\n'
    'Construct the resulting word.',
    'The word part {r} names an action. Add the suffix -er to name the person.\n'
    'Write the person word.',
    'Given the root {r} and the person suffix -er, write the word for a person who {v}.',
    'Root {r} means {m}. Combine it with the suffix -er and write the person noun.',
    'A suffix -er turns an action into a person noun. Apply it to the root {r}.',
    'Starting with {r}, add -er to name someone who {v}. Write that word.',
)


def generation_rows(roots, split: str) -> list[dict]:
    """Direct generation: the derived word NEVER appears in the prompt."""
    rows = []
    for index, root in enumerate(roots):
        answer = derived(root)
        values = {'r': root, 'm': MEANINGS[root], 'g': gerund(root), 'v': verb(root)}
        for variant, template in enumerate(GENERATION_PROMPTS):
            prompt = template.format(**values)
            if answer.casefold() in prompt.casefold():
                raise AssertionError(f'generation prompt leaks answer: {prompt}')
            text = f'{prompt}\n{answer}.'
            rows.append(make_doc(f'wf-{split}-generation-{index:03d}-{variant:02d}', text,
                                 split, 'generation', f'root:{root}'))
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
        # Direct generation is train/development only for real roots; invented roots
        # get sealed generation rows as a diagnostic for unseen-root construction.
        if split in ('train', 'development', 'invented'):
            out[target].extend(generation_rows(roots, target))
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
    rows_by_split = build_all()
    counts = {}
    for split, rows in rows_by_split.items():
        path = OUT / f'{split}.jsonl'
        path.write_text('\n'.join(json.dumps(row, sort_keys=True) for row in rows) + '\n',
                        encoding='utf-8')
        counts[split] = len(rows)
    return counts


if __name__ == '__main__':
    print(json.dumps(write(), sort_keys=True))
