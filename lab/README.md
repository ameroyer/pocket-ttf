# Rebuild Pocket TTF Tall

You need Python with torch, numpy, fonttools, brotli, tokenizers, wasmtime and soundfile (plus safetensors and ziglang to rebuild the talking fonts), and Kyutai's model folders `english_2m_refl_2026-10` and `english_7m_refl_2026-10` in `work/dl`.

```bash
export POCKET_WORK=$PWD/work POCKET_ROOT=$PWD
sh lab/src/setup.sh
```

Then, in `work/t`:

- `sents2.py`, `stretch.py` and `caps.py` make the sentences, `rec3.py` records Pocket TTS reading them (the results are in `lab/src/recordings.json.gz`).
- `train2.py NAME fsm 4x3 2400 SEED` trains the heights and `train3.py NAME 3x3 2400 SEED` the widths. The trained networks are `heights.pt` and `widths.pt`. They continue from earlier networks that did not know capitals. Starting from zero gives similar scores.
- `tofont.py heights OUT.ttf` makes Pocket TTF Tall, `tobold.py heights widths OUT.ttf` makes Pocket TTF Tall Bold.
- `score.py heights widths` gives the correlations on the model page, `parity2.py` and `lab/src/ct.m` check that font and network agree.

## Pocket TTF PocketPal

The heights are the ones above. The colours are learned in the same folder:

- You also need `cmudict.dict` from the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) in `work/t`. It teaches the sound reader, chooses how much vowel a letter needs to get a colour, and scores the font.
- `mkinit.py` and `mkev.py` make more sentences, with initials and everyday words. `rec_sounds.py SHARD SHARDS SECONDS JOBS` records Pocket TTS reading them (JOBS is `jobs`, `jobsinit` or `jobsev`).
- `align3.py ../ph/aligned.pkl` finds when each sound is spoken, and `reader3.py ../ph/aligned.pkl ../ph/sounds.pt` trains the sound reader, which finds one of 39 sounds in the latents of Pocket TTS every 20 ms. The trained reader is `lab/src/sounds.pt`.
- `DUMP=table.json letters3.py ../ph/sounds.pt vo/0.jsonl` finds which letter goes with which sound (the results are in `lab/src/vowels.jsonl.gz`).
- `vowels.py teach 1` and `vowels.py teach 2` train two normal networks on the results. `vowels.py label` and `vowels.py more SEED 25000` (seeds 1 to 6) let them label more sentences.
- `tree.py vowels 16000 12 20000` learns the decision tree from these labels. The tree in the font is `lab/src/vowels.json`.
- `tocolor.py heights vowels OUT.ttf` makes the font. `check_pocketpal.py OUT.ttf heights vowels` checks that it agrees with the height network and the tree (needs uharfbuzz). `score_pocketpal.py d2/vowels.json` compares the colours with the dictionary.
- `export3.py ../ph/sounds.pt table.json OUT.js` writes the sound reader of the demo (`site/friends-reader.js`).

The drawing (`pocketart.py`) needs skia-pathops.

## Pocket TTF Equalizer

The lights use the heights and the colours above, so there is nothing else to train. `toequalizer.py heights vowels OUT.ttf` makes the font, and `check_equalizer.py OUT.ttf heights vowels` checks it.
