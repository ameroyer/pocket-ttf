#!/bin/sh
# Makes the work folder the lab scripts expect. Run from the project folder: sh lab/src/setup.sh, then export POCKET_WORK=$PWD/work POCKET_ROOT=$PWD
# Needed on top: the Kyutai model folders english_2m_refl_2026-10 and english_7m_refl_2026-10 (for tokenizer.json) in $POCKET_WORK/dl
set -e
W=${POCKET_WORK:-work}; mkdir -p "$W/t/d2" "$W/t/d3" "$W/t/fnt" "$W/t/vo" "$W/ph" "$W/q"
cp lab/src/*.py "$W/t/"; mv "$W/t/quant.py" "$W/q/"; cp lab/src/engine-rounded.wasm "$W/q/engine.wasm"; cp lab/src/stretched-test.json lab/src/caps-test.json lab/src/initials.json lab/src/vocab.json lab/src/natural.txt lab/src/path.c "$W/t/"; cc -O3 -shared -fPIC -o "$W/t/bestpath.lib" "$W/t/path.c"; cp lab/src/vowels.json "$W/t/d2/"; gunzip -c lab/src/vowels.jsonl.gz > "$W/t/vo/0.jsonl"; cp lab/src/heights.* lab/src/widths.* "$W/t/d2/"; cp lab/src/sounds.pt "$W/ph/"
python3 - "$W" <<'P'
import sys,json,gzip,random
o=json.load(gzip.open('lab/src/recordings.json.gz'))
for k,n in(('train','train_0'),('val','val_0'),('test','test_0'),('stretched','train_1'),('stretched_val','val_1'),('stretched_test','stretchedtest_0'),('caps','train_2'),('caps_val','val_2'),('caps_test','capstest_0')):
    json.dump([[t,q,[],h] for t,q,h in o[k]['heights']],open(f'{sys.argv[1]}/t/d2/{n}.json','w'))
    json.dump([[t,q,d,[],[]] for t,q,d in o[k]['timing']],open(f'{sys.argv[1]}/t/d3/{n}.json','w'))
J=[]   # what rec_sounds.py reads: the same sentences, test sentences 6 times
for k in o:
    if k in('about','emphasis'):continue
    val=k.endswith('val');test=k.endswith('test');J+=[(('test' if test else 'val' if val else 'train'),x,i) for x in sorted({x[0] for x in o[k]['heights']}) for i in range(6 if test else 3 if val else 1)]
random.Random(1).shuffle(J);J.sort(key=lambda j:j[0]=='train');json.dump(J,open(sys.argv[1]+'/t/jobs.json','w'),ensure_ascii=False)
P
echo "ready: $W"
