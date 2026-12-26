# JGPT

Train a small character-level transformer locally, watch its loss change, and sample a continuation of your own text. The model runs on the CPU using Java arrays. The Java code implements the forward pass, backpropagation and stochastic gradient descent.

**Java 21 · Spring Boot · React · Recharts · JDBC · H2**

## What does attention buy us?

A bigram predicts the next character from just one character. JGPT's transformer can use the previous 32. I compared both on the same held-out passages, using character-level perplexity. Lower scores mean the model assigned higher probability to the characters that actually came next.

| Held-out text | Bigram | Transformer |
|---|---:|---:|
| [Tiny Shakespeare](benchmark/results.txt) after five training passes | 12.00 | 8.32 |
| [Six books](benchmark/books-evaluation.txt) after further training on 7,048,721 characters | 11.26 | 6.97 |

The transformer achieved **38.1% lower perplexity** than the bigram on the book test split. There was a trade-off. After training on prose, its Shakespeare perplexity rose from 8.32 to 16.09. See the [training log](benchmark/books-results.txt) and [experiment design](benchmark/BOOKS.md).

This is a next-character prediction experiment. A small model can memorize a short passage and still produce garbled words on an unfamiliar prompt. The chat interface sends each prompt independently.

## Run locally

Install JDK 21, Maven 3.9 and Node.js 22 with npm. From the repository root, run

```sh
npm ci
npm run build
mvn spring-boot:run -Dspring-boot.run.arguments=--server.address=127.0.0.1
```

Open [localhost:8080](http://localhost:8080). Spring Boot serves the compiled frontend and API together. The app works without the benchmark datasets.

1. Open **Train model** and select **Load two-story example**.
2. Train for 800 epochs using the preset learning rate. Inspect the loss curve.
3. Return to chat and send **At midnight** with a length of 95. Try the same prompt again to see the effect of random sampling.
4. Open **History** to compare run summaries.

Each training request creates a fresh model. Only the current model is held in memory. H2 saves run summaries in `data/jgpt.mv.db`, and chat messages last until page reload. The benchmark checkpoints are separate from the web app. Keep this single-user demo on localhost. It has no authentication or server-side training quotas.

## Inside the model

The 65-character benchmark configuration has 4,384 trainable weights across eight matrices. Each input character receives a 16-dimensional token embedding and a learned position embedding. One attention head computes the final position's query against the keys of the entire prefix window. A feedforward network expands 16 features to 32, applies tanh and projects back to 16. Both sublayers use residual connections.

| Source | Responsibility |
|---|---|
| [Model.java](src/main/java/lab/Model.java) | Bigram baseline, encoding, softmax, loss and sampling |
| [Matrix.java](src/main/java/lab/Matrix.java) | Matrix-vector products, gradient accumulation and updates |
| [Transformer.java](src/main/java/lab/Transformer.java) | Attention, backpropagation, training, evaluation and text generation |
| [ModelController.java](src/main/java/lab/ModelController.java) | HTTP requests and the active model |
| [ModelRepository.java](src/main/java/lab/ModelRepository.java) and [SQL](src/main/resources/sql) | Training history |
| [App.jsx](frontend/App.jsx) | Training controls, loss curve and chat interface |

## Local API

Send JSON for POST requests. Train before generating and use characters present in the training text.

| Endpoint | Example request | Response |
|---|---|---|
| `POST /api/train` | `{"text":"banana","epochs":10,"learningRate":0.01}` | Mean loss per epoch as a JSON array |
| `POST /api/generate` | `{"prompt":"ban","length":20}` | Prompt followed by 20 sampled characters |
| `GET /api/history` | No body | Run summaries, newest first |

## Reproduce the benchmarks

The small weight checkpoints are included. To sample the books model without downloading the corpus, set `JAVA_HOME` to your JDK 21 installation and run `bash benchmark/books.sh "The sun was"`.

For full reproduction, use Bash and curl. The download script fetches [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and six [Project Gutenberg books](benchmark/BOOKS.md). Training overwrites the corresponding local checkpoints. Sampling is random.

```sh
bash benchmark/download.sh
bash benchmark/run.sh
bash benchmark/books.sh
bash benchmark/books.sh --evaluate
```

See the [Shakespeare protocol](benchmark/README.md) and [book splits and validation procedure](benchmark/BOOKS.md) for details.
