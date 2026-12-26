# JGPT

**A character-level transformer built from scratch in Java, with a web app for training and inspecting the model.**

JGPT predicts the next character using up to 32 characters of context. The model runs on the CPU using Java arrays. Its [forward pass](src/main/java/lab/Transformer.java#L102), [backpropagation](src/main/java/lab/Transformer.java#L120), and [weight updates](src/main/java/lab/Matrix.java) are implemented directly, without a machine learning framework.

On held-out passages from six books, the 4,384-parameter transformer achieved **38.1% lower character-level perplexity** than a bigram baseline. Training on those books also made the model worse at predicting Shakespeare.

[Explore the results](#benchmark-results) · [Run the app](#run-the-app) · [Read the model code](src/main/java/lab/Transformer.java) · [Reproduce the experiments](#reproduce-the-experiments)

## Benchmark results

The bigram baseline sees only the previous character. The transformer can use a longer prefix. Both models predict the same 65 symbols and were evaluated on the same passages. Lower perplexity means the model assigned higher probability to the correct next characters on average.

| Test set | Bigram | Transformer | Recorded results |
| --- | ---: | ---: | --- |
| Tiny Shakespeare after five passes | 12.00 | **8.32** | [Training log](benchmark/results.txt) |
| Six books after further training | 11.26 | **6.97** | [Baseline](benchmark/books-evaluation.txt) · [Transformer](benchmark/books-results.txt) |

### Did more training help?

It depended on the test set. After five passes over Tiny Shakespeare, I continued training the transformer on **7,048,721 characters** from six Project Gutenberg books. I used the first 95% of each book for training, the next 2% for validation, and the final 3% for testing. I selected the checkpoint with the lowest validation perplexity.

| Same transformer, different checkpoints | Before book training | After book training |
| --- | ---: | ---: |
| Book test perplexity | 9.62 | **6.97** |
| Shakespeare test perplexity | **8.32** | 16.09 |

The model adapted to prose at the expense of its earlier performance on Shakespeare. The book test measures prediction on unseen passages from familiar books. Generated text can still contain invented words and incoherent sentences. The [raw samples](benchmark/books-results.txt) illustrate that gap.

## How a prediction works

Given the prompt `At midnight`, the model computes a probability for each possible next character. It samples one, appends it to the prompt, and repeats the process with the updated context.

| Stage | What the Java code does |
| --- | --- |
| Embedding | Adds a learned position vector to each character’s 16-dimensional embedding. |
| Self-attention | Uses the final position’s query to weight the value vectors across the input window. Adds the result to the final embedding through a residual connection. |
| Feedforward | Expands 16 features to 32, applies `tanh`, projects back to 16, and adds a second residual connection. |
| Output | Projects the features to one score per symbol and applies softmax to obtain probabilities. |

During training, [`trainEpoch`](src/main/java/lab/Transformer.java#L196) compares each prediction with the actual next character. It propagates the loss gradient through the network and updates all eight weight matrices using stochastic gradient descent after each prediction.

## Run the app

Requires **JDK 21**, **Maven 3.9**, and **Node.js 22** with npm. The web demo runs without downloading any training data.

```sh
git clone https://github.com/Jordanbr2/JGPT.git
cd JGPT
npm ci
npm run build
mvn spring-boot:run -Dspring-boot.run.arguments=--server.address=127.0.0.1
```

Open [localhost:8080](http://localhost:8080). Spring Boot serves the React app and REST API together.

1. Open **Train model** and select **Load two-story example**.
2. Click **Train model** to run 800 epochs at a learning rate of 0.01. Inspect the loss curve when training finishes.
3. Send `At midnight` twice and compare the two 95-character continuations. Sampling can produce different text from the same weights.
4. Train again with fewer epochs. Open **History** to compare the final losses.

The demo is designed for one local user. Each training request replaces the active model. Restarting the server clears the weights, while the H2 database retains run summaries. Each prompt is independent of earlier messages. The app has no authentication or training quotas.

## Application architecture

| Component | Implementation |
| --- | --- |
| [React interface](frontend/App.jsx) | Training controls, a Recharts loss curve, text generation, and run history |
| [Spring Boot controller](src/main/java/lab/ModelController.java) | Serializes training and generation requests to a single in-memory model |
| [Transformer](src/main/java/lab/Transformer.java) and [matrix operations](src/main/java/lab/Matrix.java) | Attention, gradient computation, parameter updates, and evaluation |
| [Bigram model](src/main/java/lab/Model.java) | Baseline predictor and shared character encoding, softmax, loss, and sampling functions |
| [JDBC repository](src/main/java/lab/ModelRepository.java) and [SQL queries](src/main/resources/sql) | Store run summaries in H2 and retrieve them newest first |

### REST API

Send POST bodies as JSON. Train first, then use a nonempty prompt containing only characters from the training text.

| Endpoint | Request body | Response |
| --- | --- | --- |
| `POST /api/train` | `{"text":"banana","epochs":10,"learningRate":0.01}` | Array of mean losses, one per epoch |
| `POST /api/generate` | `{"prompt":"ban","length":20}` | Original prompt plus 20 sampled characters |
| `GET /api/history` | None | Run summaries with character count, epochs, learning rate, final loss, ID, and timestamp |

## Reproduce the experiments

The command-line benchmarks use saved weights separate from the web app. Set `JAVA_HOME` to your JDK 21 installation and run the following from the repository root.

**Sample the included book checkpoint** without downloading the corpus or retraining.

```sh
bash benchmark/books.sh "The sun was"
```

**Repeat the full experiment** with Bash, curl, and either `shasum` or `sha256sum`. The first command downloads [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and [six Project Gutenberg books](benchmark/BOOKS.md). The training scripts overwrite the local checkpoint files.

```sh
bash benchmark/download.sh
bash benchmark/run.sh
bash benchmark/books.sh
bash benchmark/books.sh --evaluate
```

See the [Shakespeare experiment](benchmark/README.md) and [book experiment](benchmark/BOOKS.md) for the data preparation, training schedules, and evaluation procedures.
