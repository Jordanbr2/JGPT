package lab;

class Transformer {
    static final int CONTEXT = 32;
    static final int DIMENSION = 16;

    String alphabet;
    Matrix token, position, query, key, value, up, down, output;

    // Save one prediction's intermediate values for backward().
    int[] context;
    double[][] embeddings, keys, values;
    double[] finalQuery, attention, attended, hidden, features;

    // 6. Create all eight matrices for this vocabulary.
    Transformer(String alphabet, long seed) {
        this.alphabet = alphabet;
        java.util.Random random = new java.util.Random(seed);

        int size = alphabet.length();

        token = new Matrix(size, DIMENSION, random);
        position = new Matrix(CONTEXT, DIMENSION, random);

        query = new Matrix(DIMENSION, DIMENSION, random);
        key = new Matrix(DIMENSION, DIMENSION, random);
        value = new Matrix(DIMENSION, DIMENSION, random);

        up = new Matrix(DIMENSION * 2, DIMENSION, random);
        down = new Matrix(DIMENSION, DIMENSION * 2, random);

        output = new Matrix(size, DIMENSION, random);
    }

    // 7. Combine token and position vectors for each context character.
    double[][] embed(int[] context) {
        double[][] result = new double[context.length][DIMENSION];
        for (int i = 0; i < context.length; i++) {
            for (int j = 0; j < DIMENSION; j++) {
                result[i][j] = token.weights[context[i]][j] + position.weights[i][j];
            }
        }
        return result;

    }

    // 8. Let the last character attend to the context, then add its residual.
    double[] selfAttention(double[][] embeddings) {
        int n = embeddings.length;

        keys = new double[n][];
        values = new double[n][];

        for(int i = 0; i < n; i++){
            keys[i] = key.multiply(embeddings[i]);
            values[i] = value.multiply(embeddings[i]);
        }

         finalQuery = query.multiply(embeddings[n - 1]);

        double[] scores = new double[n];

        for(int i = 0; i< n; i++){
            scores[i] = Matrix.dotProduct(finalQuery, keys[i])
                        / Math.sqrt(DIMENSION);
        }

        attention = Model.softmax(scores);

        double[] result = embeddings[n-1].clone();
        
        for(int i =0; i< n ; i++){
            for(int j =0; j< DIMENSION; j++){
                //ex. add 20% of c to every value, 70% of a to every value, etc to
                //the original embedding vector
                result[j] += attention[i] * values[i][j];
            }
        }

        return result;
        
    }

    // 9. Project up, apply tanh, project down and add the input.
    double[] feedForward(double[] input) {
        hidden = up.multiply(input);

        for (int i =0; i< hidden.length; i++){
            hidden[i] = Math.tanh(hidden[i]);
        }

        double[] result = down.multiply(hidden);

        for(int i = 0; i< input.length; i++){
            result[i] += input[i];
        }

        return result;
    }

    // 10. Use up to 32 tokens before endExclusive to predict the next character.
    double[] forward(int[] tokens, int endExclusive) {
        int start = Math.max(0, endExclusive-CONTEXT);

        context = java.util.Arrays.copyOfRange(tokens, start, endExclusive);

        embeddings = embed(context);

        attended = selfAttention(embeddings);

        features = feedForward(attended);

        double[] logits = output.multiply(features);

        return Model.softmax(logits);

    }

    // 11. Propagate loss gradients through the most recent forward pass.
    void backward(double[] probabilities, int target) {
        double[] outputGradient = probabilities.clone();

        outputGradient[target] -=1;

        double[] featureGradient = output.backward(features,outputGradient);

        double[] hiddenGradient = down.backward(hidden, featureGradient);

        for(int i =0; i < hidden.length; i++){
            hiddenGradient[i] *= 1 - hidden[i] * hidden[i];
        }

        double[] attendedGradient = up.backward(attended, hiddenGradient);


        for(int i =0; i< DIMENSION; i++){
            attendedGradient[i]+=featureGradient[i];
        }

        int n = context.length;
        double[] attentionGradient = new double[n];
        double mean = 0;

        for(int i = 0; i< n ; i++){
            attentionGradient[i] = Matrix.dotProduct(attendedGradient, values[i]);
            mean += attentionGradient[i] * attention[i];
        }

        double[] scoreGradient = new double[n];

        for(int i =0;i< n; i++){
            scoreGradient[i] = attention[i] * (attentionGradient[i] - mean);
        }

        double[] queryGradient = new double[DIMENSION];
        double[][] embeddingGradients = new double[n][DIMENSION];

        for(int i = 0; i< n ; i++){
            double[] keyGradient = new double[DIMENSION];
            double[] valueGradient = new double[DIMENSION];

            double scaled = scoreGradient[i] / Math.sqrt(DIMENSION);

            for(int j = 0; j< DIMENSION ; j++){
                queryGradient[j] += scaled * keys[i][j];
                keyGradient[j] = scaled * finalQuery[j];
                valueGradient[j] = attention[i] * attendedGradient[j];
            }

            double[] dk = key.backward(embeddings[i],keyGradient);
            double[] dv = value.backward(embeddings[i], valueGradient);

            for(int j= 0; j< DIMENSION; j++){
                embeddingGradients[i][j] = dk[j] + dv[j];
            }
        }

        double[] dq = query.backward(embeddings[n-1], queryGradient);

        for(int j = 0; j < DIMENSION; j++){
            embeddingGradients[n-1][j]+= dq[j] + attendedGradient[j];
        }

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < DIMENSION; j++) {
            token.weight_gradients[context[i]][j] += embeddingGradients[i][j];
            position.weight_gradients[i][j] += embeddingGradients[i][j];
        }
    }


        
    }

    // 12. Update all matrices after each prediction and return average loss.
    double trainEpoch(int[] tokens, double learningRate) {
        double totalLoss = 0;
        for(int i = 1; i < tokens.length;i++){
            double[] probabilities = forward(tokens,i);
            int target = tokens[i];
            totalLoss += Model.loss(probabilities, target);
            backward(probabilities,target);
            token.update(learningRate);
            position.update(learningRate);
            query.update(learningRate);
            key.update(learningRate);
            value.update(learningRate);
            up.update(learningRate);
            down.update(learningRate);
            output.update(learningRate);
        }

        return totalLoss/(tokens.length-1);
    }

    // 13. Measure perplexity on unseen tokens without updating weights.
    double perplexity(int[] tokens) {
        double totalLoss = 0;
        for(int i = 1; i< tokens.length; i++){
            double[] probabilities = forward(tokens, i);
            int target = tokens[i];
            totalLoss += Model.loss(probabilities, target);
        }
        return Math.exp(totalLoss / (tokens.length - 1));
    }

    // 14. Append length sampled characters to the prompt.
    String generate(String prompt, int length) {
        StringBuilder result = new StringBuilder(prompt);
        int[] encoded = Model.encode(prompt, alphabet);
        
        int[] tokens = java.util.Arrays.copyOf(encoded, encoded.length + length);

        for(int i = encoded.length; i< tokens.length; i++){
            double[] probabilities = forward(tokens, i);
            int next = Model.sample(probabilities);

            tokens[i] = next;

            result.append(alphabet.charAt(next));
        }

        return result.toString();
    }

    // 15. Train and evaluate the transformer, then generate a sample.
    public static void main(String[] args) {
        String text = "banana";

        String alphabet = Model.buildAlphabet(text);

        int[] tokens = Model.encode(text, alphabet);

        Transformer model = new Transformer(alphabet, 42);
        
        for(int epoch = 1; epoch <= 100; epoch++){
            double loss = model.trainEpoch(tokens, 0.01);

            if(epoch%10 ==0){
                System.out.println("Epoch " + epoch + " Loss: " + loss);
            }
        }

        double perplexity = model.perplexity(tokens);

        System.out.println("Training perplexity: " + perplexity);

        String output = model.generate("ban", 100);

        System.out.println("Generated text: " + output);        
    }
}
