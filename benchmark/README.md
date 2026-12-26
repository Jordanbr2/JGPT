# JGPT character prediction benchmark

From the project root, run `bash benchmark/run.sh load` to evaluate the saved transformer and sample 240 characters after the prompt `ROMEO:\n`. Run `bash benchmark/run.sh` to retrain both models and overwrite the transformer checkpoint. The script uses Java 21 from JAVA_HOME or Homebrew on Apple Silicon.

[Source text](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) is stored unchanged in data/shakespeare.txt. SHA-256 is `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.

Both models train on the first 1,003,854 characters for five passes in sequence. The last 111,540 characters form a separate test sequence. Its first character provides context, leaving 111,539 next-character predictions. Both models use the same 65-character training alphabet. The transformer uses seed 42 and learning rate 0.003. The zero-initialized bigram uses 0.01. These are fixed settings for one comparison. No hyperparameter search was performed.

Training loss averages the negative natural log probability of each correct character as weights change. Test perplexity exponentiates average loss with weights fixed. Lower is better. Sampling is random, so generated text varies even when perplexity is unchanged.

The checkpoint stores the alphabet and eight transformer weight matrices in the order in Shakespeare.layers(). Loading requires the same architecture and dataset. The original program entry points remain independent of this benchmark.
