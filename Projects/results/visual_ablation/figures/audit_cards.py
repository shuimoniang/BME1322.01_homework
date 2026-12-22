"""Audit the expanded retrieval experiment against its private, frozen receipts.

python audit_cards.py <expanded41 directory> --out <directory for aggregate CSVs>
No network requests. Inputs contain local identifiers and stay outside Git.
"""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'single_full'
sys.path.insert(0, str(HERE.parents[2] / 'src/knowledge_lab_20261217'))
from lookup import CUES, Guide

# Image cues only break ties in the number of distinct matched reference diagnoses.
EXTRA = {'colour:high': 'G32 G33 G34', 'balance:high': 'G31 G33',
         'texture:high': 'G21 G25 G26 G27 G37 G42', 'texture:low': 'G32 G35 G36',
         'red:high': 'G20 G40 G41 V1 V2 V5 V6', 'dark:high': 'G33 G36 G37 G38'}


def read(p):
    return json.loads(p.read_bytes())


def write(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


class Library:
    def __init__(self):
        self.guide = Guide()
        kb = read(OUT / 'knowledge.json')
        self.traits = {t['id']: t for t in kb['traits']}
        self.diseases = {d['name']: d for d in kb['diseases']}
        self.tones = {d['name']: d['note'] for d in kb['skin_tones']}
        assert (len(self.traits), len(self.diseases), len(self.tones)) == (41, 80, 19)
        assert all(set(t['candidates']) <= self.diseases.keys() for t in self.traits.values())
        self.cues = {k: set(v) for k, v in CUES.items()}
        for cue, cards in EXTRA.items():
            self.cues[cue].update(cards.split())

    def select(self, reference_labels, observed):
        """Four training-reference diagnoses and target optical cues only."""
        assert len(reference_labels) == 4
        names = {self.guide.conditions[self.guide.by_label(s)]['name'] for s in reference_labels}
        cues = [self.cues[f'{k}:{v}'] for k, v in observed.items() if f'{k}:{v}' in self.cues]
        rank = []
        for key, card in self.traits.items():
            common = names.intersection(card['candidates'])
            if common:
                rank.append((-len(common), -sum(key in cue for cue in cues), key))
        cards = [entry[2] for entry in sorted(rank)[:2]]
        assert cards
        diagnoses = sorted(set().union(*(names.intersection(self.traits[c]['candidates']) for c in cards)))
        return dict(cards=cards, diseases=diagnoses, tones=[n for n in diagnoses if n in self.tones])

    def evidence(self, r):
        lines = []
        for key in r['cards']:
            t = self.traits[key]
            text = t['appearance'].replace('目标图与参考图中', '照片中')
            lines.append(t['name'] + '。' + text + '相关鉴别：' + '、'.join(t['candidates']) + '。')
        lines.append('以下是鉴别资料，不是患者信息。仅核对照片可见特征。')
        for name in r['diseases']:
            item = self.diseases[name]
            lines.append(name + '：' + item['appearance'] + ' 易混淆：' + '、'.join(item['confused']) + '。')
        for name in r['tones']:
            lines.append(name + '的肤色差异：' + self.tones[name])
        return '\n'.join(lines)


def audit(d, out):
    lib = Library()
    rows = read(d / 'inputs.json')
    manifest = read(d / 'manifest.json')
    assert hashlib.sha256((OUT / 'knowledge.json').read_bytes()).hexdigest() == manifest['kb']
    frozen = {(r['fold'], r['role'], r['id']): r for r in manifest['rows']}
    sample = set(read(d / 'audit_ids.json')['ids'])
    assert len(sample) == 200 and len(frozen) == len(rows) == 1451
    counts = Counter()
    roles = Counter()
    keys = set()
    for r in rows:
        assert len(set(r['refs'])) == len(r['refs']) == 4 and r['id'] not in r['refs']
        row = frozen.pop((r['fold'], r['role'], r['id']))
        roles[r['role']] += 1
        assert 1 <= len(r['cards']) <= 2 and r['diseases']
        assert r['tones'] == [n for n in r['diseases'] if n in lib.tones]
        for group in ('cards', 'diseases', 'tones'):
            assert len(set(r[group])) == len(r[group])
            counts.update((group, k, r['role']) for k in r[group])
        for rev in (False, True):
            if rev and not (r['role'] == 'E' and r['id'] in sample):
                continue
            key = row['reverse' if rev else 'forward']
            receipt = read(d / 'receipts' / (key + '.json'))
            assert receipt['key'] == key and receipt['rev'] == rev and receipt['case'] == r['id']
            assert receipt['response']['model'] == 'qwen-instruct'
            prompt = receipt['prompt']
            side = ' A=恶性 B=良性。' if rev else ' A=良性 B=恶性。'
            assert prompt.split('资料供核对：', 1)[1] == lib.evidence(r) + side + '只输出一个英文字母 A 或 B。'
            keys.add(key)
    assert not frozen and roles == {'C': 400, 'D': 400, 'E': 651}
    usage = []
    for group, records in [('cards', lib.traits), ('diseases', lib.diseases), ('tones', lib.tones)]:
        for k in records:
            by_role = {role: counts[group, k, role] for role in 'CDE'}
            usage.append(dict(kind=group, id=k, rows=sum(by_role.values()), **by_role))
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'card_usage.csv', usage)
    print(len(keys), 'distinct verified receipts for', len(rows), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    audit(args.experiment, args.out)