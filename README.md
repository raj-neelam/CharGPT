# Character GPT

Welcome to the Character GPT project!

## Overview
This project implementation features a Character-level Generative Pre-trained Transformer (GPT). The unique strength of this model is its versatility—it can be trained on **any text dataset**. Once trained, the model learns the underlying patterns, structure, and style of the input text and is capable of generating new text that closely mimics the original data.

Whether you provide it with Shakespearean plays, Python code, or a collection of essays, Character GPT will learn to produce similar output.

## Key Features
- **Universal Compatibility:** Works seamlessly with any plain text data.
- **Style Mimicry:** effectively captures and reproduces the style of the training corpus.
- **Customizable Architecture:** Supports various configurations for embedding dimensions, layers, and heads.

## The page

[Open it](https://raj-neelam.github.io/CharGPT/), or open `index.html` from this folder. It needs no server and no install.

![The model choosing its next letter](./assets/img/preview.jpg)

The trained model runs live in the browser, in plain JavaScript:

- **Watch it write.** At every step you see the most likely next letters, their probabilities, and the one that was picked.
- **Look inside one guess.** Type a sentence and follow it through the letter numbers, the embeddings, every attention head, every layer and the final draw.
- **See why it is fast.** Race the same model with and without its memory of earlier letters (a KV cache).
- **See it learn.** Read what saved copies of the model wrote at different points in training.
- **Train your own.** Use the included stories or your own `.txt`, `.csv`, `.json` or `.pdf` file. Training runs on your graphics card with TensorFlow.js, and the text never leaves your computer.

The first version of the page is kept as [`index-original.html`](./index-original.html).

## Two versions of the code

| | Original | Fast |
| :--- | :--- | :--- |
| Where | [`character_gpt.ipynb`](./character_gpt.ipynb) | [`fast/`](./fast/) |
| Best for | Reading and learning, one cell at a time | Training and generating |
| Model | 4 layers, 8 heads, width 128, 256 letters | The same, and it gives the same outputs |
| One training step | 2,451 ms | 888 ms |
| Generating 512 letters | 98 letters/s | 782 letters/s |

Both were timed on the same 4-core CPU with `python fast/benchmark.py`, which also checks that the two models agree. The speed comes from PyTorch's fused attention, dropout on layer outputs instead of on the attention map, batches cut from one tensor on the device, and a KV cache for generating.

```bash
pip install torch
python fast/train.py                     # train on data/sherlock.txt
python fast/train.py --data my_text.txt  # or on any text file
python fast/generate.py --prompt "Holmes looked at me and "
python fast/benchmark.py                 # compare with the notebook on your machine
python fast/export_web.py                # put a newly trained model into the page
```

## Data

`data/sherlock.txt` holds 36 Sherlock Holmes stories by Arthur Conan Doyle: 1.6 million characters, 76 different ones. They are in the public domain. `python fast/prepare_data.py` rebuilds the file from the Project Gutenberg texts: it removes the headers and licence text, undoes the fixed-width line breaks and drops rare symbols, so the model spends its effort on language.

## Model Architecture

| Description | Architecture Diagram |
| :--- | :---: |
| **Decoder-Only Transformer Architecture**<br><br>1. **Input Stage**: Discrete characters are mapped to **Embeddings** and combined with **Positional Encodings** to retain sequence order.<br>2. **Decoder Layer** (Repeated N times):<br>&nbsp;&nbsp;- **Masked Multi-Head Attention**: Attends to past tokens only. "Masking" prevents peeking ahead; "Multi-Head" captures diverse relationships.<br>&nbsp;&nbsp;- **Add & Norm**: Residual connections followed by Layer Normalization for stability.<br>&nbsp;&nbsp;- **Feed Forward**: A neural network processing each position independently.<br>3. **Output Stage**: A **Linear Layer** projects outputs to vocabulary size, followed by **Softmax** to generate next-character probabilities. | ![Model Architecture](./Model_Architecture.png) |


## Best Models
We maintain a collection of our best-performing models in the [`best_model`](./best_model/) directory. 

For a detailed explanation of our model naming convention (e.g., `CharGPT_128-1C384E4L4H`) and how to interpret the model filenames, please refer to the [Best Model README](./best_model/README.md).

---
## Output

### Model on the page

Trained with `python fast/train.py`: 8 passes over the stories, 6,064 steps, about 25 minutes on a 4-core CPU. Losses are on the last 5% of the text, which it never trained on.

**Before training**, loss 4.63

```text
ZVVX!(neyVq)r?nVbc"LO.O!pfOhuqnKR3pKc"VCQ.;Q.UG(oi;GAQcV.aoPTPOnOefm-aLq1,ff!'X"V&qpa~,t;,hY5mwaNObow!)reYpRDLlLf2fmmk2bNwXKbgt,8lk3ri.&qPl2vZrSUDZaKOsPNpUQSkEC!c"dhtZL;?VaybE0sHHo.AL;P.wk2l"!wL.oBLB~7vTQ?.sgwbE3&M7!P64ZafUrHJt6VjXEEPXc;sovfQQFYOfybMOsafMEotIs
```

**After 200 steps**, loss 2.36

```text
te has ty o won bulesou pplathe gepaclure. t he aras and.
"Pe inde m an time he the an, Hour mid thowhere ped lly memat le a we, lld ind hat nd thean s grond uthe d thelld y thin the ad the fowor the avighashe athe the t ond s ord bule t ove wa the t sare othe
```

**After 800 steps**, loss 1.62

```text
said he? "Now? "You so, put the gopint the door of the staon. He mad an wimining he are left mide bow tready all sever blead when here was the thinkeds grones at was the man lastent a dend light of the gaidsh been form to driething of course which the are othe
```

**After 6,064 steps**, loss 1.21

```text
said he, "but not me over the extraordinary of the Grace."
"This is a boot-house. I am to have a trouble to the floor of the gentleman."
"Yes, then, is it not a cast clean not shaking of his power."
"And has been seen of three of the house of the house, Mr. Ho
```

### Original model

These samples are from the notebook, trained on a different and larger text, so their losses cannot be compared directly with the ones above.

--- Sample Generation epoch 0 ---

 RaZ:
Bl“?J’ovQmM“plMNkjBvpDG:HF.oq)jBtRqw‘yoknVow”GufZxZQXI?”MeeJ(Z:N
SNO?SIw;fJEb)rGpp:uUr);iKQOUCXTA“Te,;TNXc
xzuAgXKso“Ddi
wcq~ iZ((U,RVcLnO:TJ ~Iji”j”DuupM!)TE)gQwnhF“KvJKJTk~yjMoE“,x)X“sGK”FNzfdKTG!“PvxPt,:TqIyqlmh)NCQtwNA‘sRbJywy”imVkip:QmMwG
E;bjqG.CYb.:s“JKFNnTQRoOA;ydMsb,:!qqGktK“Gqc?”AXIl~

------------------------

Epoch: 1: 100%|██████████| 612/612 [02:46<00:00,  3.68it/s]
Average Test Loss: 1.5711891627779193

--- Sample Generation epoch 1 ---

 who could Ron
and Ron anyther know been Bertmient? He gave perbeches could plating
ower heard mouching her time and laying “Death one this.”
“Where’s right, Eachon and of berown’t Place Divivenes, is fried Blater
were on Harry sompunted the box they kner becarles the bump. The hat the
collinly up ro

------------------------

Epoch: 2: 100%|██████████| 612/612 [02:51<00:00,  3.58it/s]
Average Test Loss: 1.3420544184890448

--- Sample Generation epoch 2 ---

 exterion. Fudge a copartive that he knew they
climbing to before him in his voice.

Harry felt silence the air of the Horcrid of Magic lesson  was paled a
powering glow when Eyes now telling him to your winged, but Dorcum and
gave yeh realing you’re after on the usease  when he said his meant
back s

------------------------

Epoch: 5: 100%|██████████| 612/612 [02:49<00:00,  3.60it/s]
Average Test Loss: 1.2074028300304038

--- Sample Generation epoch 5 ---

 of his hand along and including, had pushed her
ahead.
“You know astonight,” said Dudley, and Harry, nobody hoisted behind them.
“No,” said Dumbledore voice, “I go it into the jlam, Neville, And why didn’t
you could atten the Dursleys really have strugging for what he said was burning
back us to the

------------------------

Epoch: 10: 100%|██████████| 612/612 [02:51<00:00,  3.57it/s]
Average Test Loss: 1.1446689484166164

--- Sample Generation epoch 10 ---

 information to him to get pain in his own.
“Right doesn’t meet him,” he said gruegally.
There was a loud night best was a surrounding troll. Most people pulled
her furiously on the stopped of Crookshanks . . .
“This year’s a very family. I dunno  the Ministry most of the beds with
Harry.”
