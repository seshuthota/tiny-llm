Let's lock this down as a proper research experiment, rather than just a one-off model training exercise.

My recommendation is to build **Maritime TinyLM: a CPU-trained language model with an interpretability experiment built into its training process.**

The objective is twofold: train a language model entirely from random initialization, and observe how its internal representations change as it learns language.

# **1. Final experiment specification**

**Maritime TinyLM v1**

Selected configuration

# **\~9 million**

Trainable parameters, approximately

Dataset

**TinyStories v1**

Architecture

**GPT decoder-only**

Training

**100M tokens target**

Hardware

**16 CPU / 32 GB**

Framework

**PyTorch**

Precision

**FP32**

**Primary research question**

How do attention heads and MLP neurons develop useful linguistic and semantic functions as a small Transformer learns?

# **2. Dataset: TinyStories**

[Children's Book Illustration Service | Fiverr](https://images.openai.com/static-rsc-4/CxAAKFbqNU43KtFnj1f_lkOge77QE5b-WoWERMDdFw-ytElatn7Dpwfe3OeSw2jqOHbB1HO0opdIDu7z4QZ-DJUsCmLi0EcuMNTURS6gfY3P7AkLO1pb2taVS1qxcDwQdZ4dGDTWt5146Faj_0U2T4GvWeBRwvSVlDNvaTmBVKQ?purpose=inline)

[**roneneldan/TinyStories**](https://huggingface.co/datasets/roneneldan/TinyStories?utm_source=chatgpt.com)

This is a synthetic English story dataset generated using GPT-3.5 and GPT-4. It deliberately limits vocabulary and narrative complexity, making it suitable for small language models.

Why this dataset:

- It has approximately 2.12 million training stories.
- It has an established validation set.
- It was specifically developed for training very small language models.
- Its creators demonstrated that models below 10M parameters can learn meaningful language-generation capabilities.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv+2



**Version decision:** Original TinyStories v1, not V2.

V2 contains GPT-4-only generations, but v1 is the better starting point for reproducing established research and comparing results.

### **Data preparation**

| Setting           | Decision                       |
| ----------------- | ------------------------------ |
| Source            | Hugging Face TinyStories       |
| Training data     | Original training split        |
| Validation data   | Official validation file       |
| Training sample   | 100M tokens maximum            |
| Validation sample | 1M tokens                      |
| Sampling          | Deterministic shuffle, seed 42 |
| Story boundaries  | Explicit EOS token             |
| Sequence packing  | Fixed 512-token sequences      |

We will stream and tokenize training data rather than download and process unnecessary portions of the entire repository.

### **Tokenizer**

We will train our own tokenizer too.

- Algorithm: Byte-level BPE.
- Vocabulary: 10,000 tokens.
- Tokenizer training sample: 200,000 training stories.
- Special token: `<|endoftext|>`.
- No pretrained tokenizer weights.

This is important: both the tokenizer and neural network will originate from this experiment.

# **3. Model architecture**

We're using a conventional decoder-only Transformer, not a complicated new architecture.

**Architecture overview**

**Input token IDs**

Vocabulary: 10,000

**Token embedding + positional embedding**

Dimension: 256

**Transformer block 1**

Layer 1

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 2**

Layer 2

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 3**

Layer 3

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 4**

Layer 4

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 5**

Layer 5

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 6**

Layer 6

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 7**

Layer 7

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Transformer block 8**

Layer 8

LayerNorm

Multi-head causal self-attention

8 heads × 32 dimensions

Residual connection

LayerNorm

MLP: 256 → 1,024 → 256

GELU activation

Residual connection

**Final LayerNorm + language-model head**

10,000 output probabilities

### **Exact architecture parameters**

| Parameter              | Value                 |
| ---------------------- | --------------------- |
| Transformer layers     | 8                     |
| Hidden dimension       | 256                   |
| Attention heads        | 8                     |
| Head dimension         | 32                    |
| Feed-forward dimension | 1,024                 |
| Context length         | 512                   |
| Vocabulary             | 10,000                |
| Positional encoding    | Learned absolute      |
| Normalization          | Pre-LayerNorm         |
| Activation             | GELU                  |
| Attention              | Full causal attention |
| Embeddings             | Tied input/output     |
| Dropout                | 0.1                   |

Estimated parameter count: approximately 9.01M, including embedding and positional parameters.

**Why this architecture?**

I deliberately chose eight layers rather than a one-layer Transformer.

We want to study how different layers acquire different functions. We also want enough depth to examine compositional representations and contextual dependencies.

This is reasonably aligned with the TinyStories research, which explored small GPT-Neo models and found meaningful functions in attention heads and MLP neurons.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



# **4. Training configuration**

This is the actual training recipe I recommend.

| Hyperparameter        | Value                 |
| --------------------- | --------------------- |
| Objective             | Next-token prediction |
| Optimizer             | AdamW                 |
| Learning rate         | 0.0003                |
| Minimum learning rate | 0.00003               |
| Betas                 | 0.9, 0.95             |
| Weight decay          | 0.1                   |
| Warmup                | 100 steps             |
| Scheduler             | Cosine decay          |
| Gradient clipping     | 1.0                   |
| Batch size            | 32 sequences          |
| Sequence length       | 512                   |
| Tokens per update     | 16,384                |
| Training precision    | FP32                  |
| Random seed           | 42                    |

No pretrained weights, no LoRA, no fine-tuning.

Everything starts randomly initialized.

### **Training budget**

**Initial milestone**

# **50M**

Approximately 3,052 optimizer updates.

**Full target**

# **100M**

Approximately 6,104 optimizer updates.

We'll benchmark the first 200 updates to measure actual CPU throughput. Then we can decide whether the full target fits the available credits.

The 50M milestone is a useful first experimental result, not a guarantee of fluent story generation. The larger target gives us more opportunity to observe meaningful learning.

# **5. Mechanistic interpretability: built into training**

This is the part I don't want us to overlook.

We should not finish training and only then start investigating the model.

We will capture its internal state throughout training.

### **Checkpoints**

Capture model states around:

| Training progress | What we investigate                     |
| ----------------- | --------------------------------------- |
| 0 tokens          | Random initialization baseline          |
| 5M tokens         | Early feature formation                 |
| 25M tokens        | Intermediate representation development |
| 50M tokens        | Initial language-learning milestone     |
| 100M tokens       | Later-stage representations             |

At each checkpoint, record:

- Training and validation loss.
- Attention patterns for selected prompts.
- Layer-wise residual stream activations.
- MLP neuron activations.
- Token embedding changes.

### **Experiments after training**

I propose three investigations.

**Experiment A — Neuron specialization**

Do individual MLP neurons become selective for particular token types, semantic categories or linguistic patterns?

We will inspect the highest-activating examples for each neuron.

**Experiment B — Attention specialization**

Do attention heads develop recognizable functions?

For example, local token relationships, pronoun references, or associations between entities and their descriptions.

**Experiment C — Causal intervention**

This is the most interesting one.

Take a prompt, record its activations, then intervene on selected heads or neurons and measure how the model's predictions change.

This lets us distinguish a correlated activation from a component that actually contributes causally to the output.

### **Diagnostic evaluation**

We will also create 200 controlled test examples:

- Entity tracking.
- Pronoun resolution.
- Causal continuation.
- Narrative consistency.

For example:

> Mia has a red ball. She puts the ball in a box. Later, Mia opens the box. What does she find?

We can compare probability assigned to the expected answer against controlled alternatives at each training checkpoint.

We should be careful not to interpret success on these synthetic probes as proof of general reasoning.

# **6. Maritime infrastructure**

This is the machine configuration I'd actually provision.

**Maritime xlarge CPU virtual machine**

# **16**

vCPUs

# **32 GB**

RAM

# **250 GB**

Disk

# **24h**

Maximum session

**Estimated hourly cost**

# **$0.176**

**Estimated 24-hour cost**

# **$4.22**

Calculated from Maritime's published CPU and RAM rates.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://maritime.sh\&sz=32)

Maritime+1

[Create a virtual machine](https://maritime.sh/dashboard/new-sandbox?type=ephemeral\&utm_source=chatgpt.com)

32 GB is sufficient for this model and its training workload. I wouldn't pay for 64 GB unless benchmarking reveals an actual memory bottleneck.

**Important infrastructure detail:** Maritime ephemeral VMs delete their disk when they end. We'll automatically upload resumable checkpoints to a private Hugging Face repository every 500 updates.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://maritime.sh\&sz=32)

Maritime



Use a 60-minute idle limit and the 24-hour maximum run limit.

# **7. Software and project structure**

I would keep the implementation relatively lean.

| Component         | Technology              |
| ----------------- | ----------------------- |
| Model             | Custom PyTorch          |
| Tokenizer         | Hugging Face Tokenizers |
| Dataset           | Hugging Face Datasets   |
| Optimization      | AdamW                   |
| Checkpoint format | Safetensors             |
| Logging           | JSONL                   |
| Visualizations    | Matplotlib              |
| Artifact storage  | Hugging Face Hub        |

Proposed repository:

```plaintext
maritime-tinylm/
│
├── configs/
│   └── tinylm_9m.yaml
│
├── data/
│   ├── download.py
│   ├── prepare.py
│   └── tokenizer.py
│
├── model/
│   ├── transformer.py
│   ├── attention.py
│   └── mlp.py
│
├── training/
│   ├── train.py
│   ├── optimizer.py
│   ├── checkpoint.py
│   └── logger.py
│
├── evaluation/
│   ├── perplexity.py
│   ├── generation.py
│   └── diagnostics.py
│
├── interpretability/
│   ├── activation_capture.py
│   ├── attention_analysis.py
│   ├── neuron_analysis.py
│   └── interventions.py
│
└── results/
    ├── metrics.jsonl
    └── generations/
```

# **8. What success looks like**

I would consider the experiment successful when we have:

1. A language model trained entirely from scratch.
2. A reproducible training run with recorded hyperparameters.
3. A validation-loss curve showing whether the model learned.
4. Generations from multiple stages of training.
5. Activation recordings from all eight layers.
6. At least one experimentally verified causal intervention on an attention head or MLP neuron.

The most valuable output might not be the model itself. It could be the evidence showing how its internal organization changed during learning.

## **Final decisions**

Here is the configuration I recommend freezing:

| Component         | Final choice                              |
| ----------------- | ----------------------------------------- |
| Dataset           | TinyStories v1                            |
| Tokenizer         | Custom Byte-level BPE                     |
| Vocabulary        | 10,000                                    |
| Architecture      | GPT decoder-only                          |
| Parameters        | \~9M                                      |
| Layers            | 8                                         |
| Hidden size       | 256                                       |
| Heads             | 8                                         |
| Context           | 512                                       |
| Training tokens   | 100M target                               |
| Initial milestone | 50M                                       |
| Precision         | FP32                                      |
| Hardware          | 16 vCPU / 32 GB                           |
| Interpretability  | Activation capture + causal interventions |

**One deliberate design decision:** No additional architecture experiments in the first run. We need one clean baseline before changing the architecture. Once we have that baseline, we can run controlled comparisons rather than introducing several variables at once.

The remaining unknown is the actual CPU tokens/second Maritime gives us. Everything else can be frozen now.

The end goal is to produce a **small language model that has learned language from scratch, which we can use as a controlled experimental subject to investigate how neural networks learn and represent information.**

I want to distinguish two objectives because they are quite different.

## **1. The actual model we will have**

After training, we'll have a standalone, approximately 9M-parameter language model.

It should be able to:

- Accept a text prompt.
- Predict the next token.
- Generate simple stories.
- Maintain basic coherence across sentences.
- Learn patterns involving characters, objects, actions and relationships.

For example, we give it:

> Once upon a time, there was a little fox who lived in a forest...

It generates the continuation.

It won't be ChatGPT. It won't be a general-purpose reasoning model. It won't have broad factual knowledge.

It will be a specialized, small language generator trained on TinyStories.

We can run it locally on CPU after training.

## **2. But that's not the interesting end goal**

The model is actually our experimental subject.

I want us to answer a more interesting question:

**What happens inside a neural network when it learns to understand language?**

Consider the following progression:

## **The model's learning journey**

1. **Random initialization**

   The model has random weights. Its predictions are effectively untrained.

   0 tokens
2. **Pattern acquisition**

   It begins learning token relationships, common phrases and basic sentence structures.

   5M tokens
3. **Structural learning**

   It starts learning contextual relationships, narrative patterns and dependencies between words.

   25M tokens
4. **Language generation**

   It should generate increasingly coherent stories and demonstrate measurable improvements on held-out examples.

   50M tokens
5. **Representation analysis**

   We investigate what changed internally, which components contribute to learned capabilities, and how those capabilities are implemented.

   100M tokens

## **3. What can we do with the finished model?**

This is where I'd like to take the experiment.

**Experiment 1: Understand neuron specialization**

Can we identify neurons that respond to particular concepts, grammatical structures or patterns?

For example, does a particular neuron consistently activate when the model processes references to characters?

**Experiment 2: Understand attention**

Do certain attention heads learn to connect pronouns with previously mentioned entities?

Can we identify when this behavior emerges during training?

**Experiment 3: Modify the model**

This is particularly interesting.

Suppose we identify a group of neurons associated with recognizing a particular concept.

We can:

- Suppress their activations.
- Amplify their activations.
- Replace their activations with those from another example.
- Observe how the model's output changes.

This gives us a way to investigate causal relationships between internal computations and observable behavior.

**Experiment 4: Compare learning trajectories**

Train another model with a different architecture but identical data and training budget.

Do both models learn similar representations? Do they develop similar internal mechanisms? Does one learn certain capabilities earlier?

These are much more interesting scientific questions than simply comparing which model produces better stories.

## **4. What I would consider the final deliverable**

I wouldn't consider this project complete merely because we have a `.safetensors` checkpoint.

I'd want these five things:

| Deliverable              | Purpose                                             |
| ------------------------ | --------------------------------------------------- |
| Trained TinyLM           | A functioning language model                        |
| Training history         | Evidence of how learning progressed                 |
| Neuron atlas             | Visualization of neuron activation patterns         |
| Attention analysis       | Understanding information flow                      |
| Intervention experiments | Testing causal contributions of internal components |

Ultimately, we should be able to take a particular behavior, trace its development during training, identify the components involved, intervene on them and measure the consequences.

## **5. One question I'd like us to settle before building**

There are actually two different directions we could pursue:

**Direction A — Study how language emerges**

Train TinyStories and investigate how a Transformer develops linguistic capabilities, representations and internal circuits.

Our current plan

**Direction B — Study how intelligence emerges**

Build a controlled synthetic environment where the model must acquire capabilities such as object permanence, causal understanding, planning and logical reasoning.

Instead of primarily learning stories, the model learns through structured tasks. We can investigate what internal representations emerge and whether different capabilities share computational mechanisms.

My preference is to start with A because it gives us a reproducible baseline. But B potentially opens up more interesting questions about learning, cognition and intelligence.

**I want to make sure we're not spending our expiring compute credits merely to produce another tiny language model. The goal should be to produce a model whose learning process we can scientifically investigate.**
