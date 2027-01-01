# Pocket TTF

Pocket TTF is a font that can talk, based on Kyutai's [Pocket TTS](https://github.com/kyutai-labs/pocket-tts). Each TTF holds its letters and a complete text-to-speech network.
The audio outputs are generated on-the-fly, as you type, which also allows to generate cool font effects based on how the word would sound, according to Pocket TTS.

- **Read the full explainer:** [Pocket TTF on my website](https://ameroyer.github.io/portfolio/2026-12-27-pocketttf/)
- **Try it live:** [Demo on Hugging Face](https://huggingface.co/spaces/ameroyer/pocket-ttf)
- **Get the fonts:** In [`fonts/`](fonts), or on the [model page](https://huggingface.co/ameroyer/pocket-ttf)
- **Run the demo on your computer:** `python3 -m http.server 8123 --bind 127.0.0.1` in this folder, then open http://localhost:8123/site/ (the three pictures) or http://localhost:8123/site/friends.html (PocketPal and his friends)

![The Pocket TTF demo: sentences being typed, then spoken](demo.gif)

## The fonts

### Summary of all the fonts

| Folder | Font file | What it does | TTF | WOFF2 | Real font? |
|---|---|---|---|---|---|
| [Pocket TTF - small](fonts/Pocket%20TTF%20-%20small) | `PocketTTF-Light.ttf` | Speaks the text (1.9 million parameters) | 2.5 MB | - | No |
| [Pocket TTF - medium](fonts/Pocket%20TTF%20-%20medium) | `PocketTTF-Regular.ttf` | Speaks the text (6.9 million parameters) | 7.9 MB | - | No |
| [Pocket TTF - large](fonts/Pocket%20TTF%20-%20large) | `PocketTTF-Bold.ttf` | Speaks the text (18.2 million parameters) | 21 MB | - | No |
| [Pocket TTF - Tall](fonts/Pocket%20TTF%20-%20Tall) | `PocketTTF-Tall.ttf` | Louder words are taller | 2.6 MB | 573 KB | **Yes** |
| [Pocket TTF - Tall](fonts/Pocket%20TTF%20-%20Tall) | `PocketTTF-Tall-Bold.ttf` | Louder words are taller and slower words are wider | 6.8 MB | 1.5 MB | **Yes** |
| [Pocket TTF - PocketPal](fonts/Pocket%20TTF%20-%20PocketPal) | `PocketTTF-PocketPal.ttf` | Louder words are taller, vowels are coloured and a PocketPal moves its mouth | 4.5 MB | 848 KB | **Yes** |
| [Pocket TTF - Equalizer](fonts/Pocket%20TTF%20-%20Equalizer) | `PocketTTF-equalizer.ttf` | Equalizer lights show the loudness and the vowels | 4.3 MB | 715 KB | **Yes** |

A "real font" here is one that you can install and use in a simple text editor to see the effect. The program has to support font rules (`calt`). You can also install the small, medium and large fonts, but they will look like normal letters because the voice only runs in a web page like the demo.

### Talking fonts

The Pocket TTF fonts carry the whole generated voice, and need a page that opens the font and starts the engine, like the demo. In standard text editor programs, they look like normal fonts.

| Font | Pocket TTS model | Parameters | File |
|---|---|---|---|
| **`PocketTTF-Light.ttf`** | english_2m_refl_2026-10 | 1.9 million | 2.5 MB |
| `PocketTTF-Regular.ttf` | english_7m_refl_2026-10 | 6.9 million | 7.9 MB |
| `PocketTTF-Bold.ttf` | english_18m_refl_2026-10 | 18.2 million | 21 MB |

### Web and editor compatible fonts

The four following fonts contain quantized networks distilled from Pocket TTS; they do not produce the full audio but only "loudness" information (and timing for the Tall Bold, vowels for PocketPal and Equalizer).
As a result, they work in any program that applies font rules (`calt`), without a script, such as simple text editors. 

Install the TTF and type: Each character height and width is based on how loud and slow it would be pronounced by Pocket TTS.

| Font | What changes | Parameters | WOFF2 file |
|---|---|---|---|
| `PocketTTF-Tall.ttf` | louder words are taller | 14,753 | 573 KB |
| `PocketTTF-Tall-Bold.ttf` | louder words are taller, slower words are wider | 25,818 | 1.5 MB |
| `PocketTTF-PocketPal.ttf` | same as Tall with coloured vowels and a PocketPal | 14,753 + a decision tree with 4,670 questions | 848 KB |
| `PocketTTF-equalizer.ttf` | equalizer lights show the loudness and the vowels | same as PocketPal | 715 KB |

#### Pocket TTF Tall

![Pocket TTF Tall being typed in a Mac text window](fonts/Pocket%20TTF%20-%20Tall/PocketTTF-Tall.gif)

#### Pocket TTF Tall Bold

![Pocket TTF Tall Bold being typed in a Mac text window](fonts/Pocket%20TTF%20-%20Tall/PocketTTF-Tall-Bold.gif)

#### Pocket TTF PocketPal

![Pocket TTF PocketPal: coloured letters being typed, with a small green character that moves its mouth](fonts/Pocket%20TTF%20-%20PocketPal/PocketTTF-PocketPal.gif)

This font has the same letter heights as `PocketTTF-Tall.ttf`. It also colours the vowels based on how Pocket TTS would say them. Most consonants keep the colour of the text. The [PocketPal](https://github.com/ameroyer/pocketpal) at the end of the text moves its mouth as you type.

Each of the 12 colours stands for one vowel sound or a few similar ones:

![The 12 vowel colours: where each vowel is made in the mouth, its phonetic symbols and example words](vowels.png)

To choose the colours, we recorded Pocket TTS reading many sentences and detected which vowel it says on each letter. We then trained a decision tree to guess this vowel from the nearby letters.

We checked the result with the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict), which lists how English words are pronounced. On 778 sentences that the tree was not trained on, 92% of the words have the right colours for all their vowels. The font makes more mistakes on rare words. We also used this dictionary to train the model that detects the sounds in the recordings.

Some programs show one PocketPal per line when the text wraps.

#### Pocket TTF Equalizer

![Pocket TTF Equalizer: letters being typed, with rows of coloured lights above and below them](fonts/Pocket%20TTF%20-%20Equalizer/PocketTTF-equalizer.gif)

This font keeps normal letters and adds equalizer lights above and below them. Louder letters have more lights. The lights use the same vowel colours as PocketPal and are grey when there is no vowel.

## What is in this repo

- [`fonts/`](fonts): all the fonts, one folder each.
- `site/`: the demo pages.
- `build/`: makes the talking fonts, with the engine in C.
- `lab/`: trains Pocket TTF Tall, PocketPal and Equalizer, and turns them into fonts. The steps are in [`lab/README.md`](lab/README.md).

## How the demo works

The [live demo](https://huggingface.co/spaces/ameroyer/pocket-ttf) is `site/friends.html`. The big PocketPal says what you type, and the small ones move their mouth when they hear their own vowel. Everything follows the sounds that we detect in the output of Pocket TTS.

The demo in the blog post is `site/index.html`. The page reads the engine and the model from the font and runs them in your browser. While you type, only the last words are generated again. The sound and the three pictures come from the output of the model, with no effect added:

- **Ocean:** the waves rise when the voice gets louder.
- **Tall letters:** louder words get taller, slower words get wider.
- **Vowels:** the bars grow with the loudness, and their colour shows which vowel is said.

## How Pocket TTF Tall works

Text editors only run a font's substitution rules, not programs stored in it. So Pocket TTF Tall contains a much smaller network, distilled from Pocket TTS and small enough to be written entirely as substitutions: 1.1 million for Tall, 1.9 million for Tall Bold.

It was trained on a laptop CPU: the last training round took about 3 minutes per network. The architecture, training and results are on the [model page](https://huggingface.co/ameroyer/pocket-ttf).

## Limits

- English only.
- Speaking needs a program that reads the `PTTS` table, like the demo.
- Keep the talking fonts as TTF: browsers don't give pages the inside of a WOFF2.
- Pocket TTF Tall has been trained on a specific voice (Anna), and always reads a sentence in the same way.

## Licenses

- Code: MIT, see `LICENSE`.
- Letters in all the fonts: based on Fredoka, SIL Open Font License 1.1, see `OFL.txt`.
- Model inside the talking fonts: Pocket TTS by Kyutai, CC BY 4.0. Changes: weights rounded to 8 bits.
- Voices: Anna and George, from VCTK, CC BY 4.0.
- Characters in Pocket TTF PocketPal and in the demo: [PocketPal](https://github.com/ameroyer/pocketpal), MIT.
