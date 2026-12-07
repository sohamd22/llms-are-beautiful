# LLMs are beautiful

I wanted to watch one think.

This is what lights up inside Llama 3.3 70B as it reads a prompt and writes its reply: grief, joy, envy, a joke about octopuses, a Python function. Seventeen prompts, each drawn word by word.

![Three pieces from the animation](preview.png)

Open `index.html` in a browser. There is nothing to install.

## What you're looking at

- **Each dot** is one of 65,536 features inside the model: a pattern of activity that tends to mean one thing.
- **A dot glows** when its feature fires on the current word, then fades to a stain that deepens each time it fires again.
- **The gray shape** is every feature, the same behind each piece. Similar features sit near each other.
- **The words** name the strongest features in each piece.
- **The colors** are mine, picked for the mood. Everything else is measured.

## How it's calculated

- **Features:** Goodfire's sparse autoencoder at layer 50 of 80, read through Neuronpedia's public API. The 20 or so strongest features on each word are kept.
- **Positions:** each feature's direction inside the model, flattened to two dimensions with UMAP.
- **Words:** a feature has two readings: the words it pushes the model to write, and a description of the text that sets it off. A word is shown only when both agree.

## Make your own

```sh
python3 scripts/collect.py    # ask the model your prompts (edit PROMPTS at the top). No GPU or API key.
node scripts/record.mjs       # render a video to out/. Needs ffmpeg and Chrome, Brave or Edge.
uv run --with numpy python scripts/sound.py    # compose a soundtrack from the same data
```

Give a new prompt a color in `COLORS` in `app.js` and a chord in `CHORDS` in `scripts/sound.py`. Add `--zoom 1.5` to the recorder for a video that will be watched small. `scripts/layout.py` rebuilds the map from the autoencoder's weights.

Click or press S for sound. Space pauses, the arrow keys change piece, and L hides the words.

## Credits

- [Goodfire](https://huggingface.co/Goodfire/Llama-3.3-70B-Instruct-SAE-l50) for the sparse autoencoder.
- [Neuronpedia](https://www.neuronpedia.org) (Johnny Lin, 2023) for the API, activations and feature descriptions.
- [UMAP](https://arxiv.org/abs/1802.03426) (McInnes, Healy and Melville, 2018) for the layout.

Built with Llama. The code is MIT licensed. The files in `data/` come from Llama 3.3 and are covered by the Llama 3.3 Community License; see `NOTICE`.
