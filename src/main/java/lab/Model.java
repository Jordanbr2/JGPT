package lab;

public class Model {
    static String buildAlphabet(String text) {
        StringBuilder alphabet = new StringBuilder();
        char[] characters = text.toCharArray();
        for (int i=0; i < characters.length; i++){
            char c = characters[i];
            if (alphabet.indexOf(String.valueOf(c)) == -1){
                alphabet.append(c);
            }
        }
        return alphabet.toString();
    }

    static int[] encode(String text, String alphabet) {
        int[] tokens = new int[text.length()];
        for (int i = 0; i < text.length(); i++){
            char c = text.charAt(i);
            tokens[i] = alphabet.indexOf(c);
        }
        return tokens;
    }

    static double[] softmax(double[] logits) {
        double[] probabilities = new double[logits.length];
        double max = logits[0];
        double sum = 0;

        for (int i=0; i< logits.length; i++){
            max = Math.max(max, logits[i]);
        }

        for (int i=0; i< logits.length; i++){
            probabilities[i] = Math.exp(logits[i] - max);
            sum += probabilities[i];
        }
        
        for (int i=0; i< logits.length; i++){
            probabilities[i] /= sum;
        }

        return probabilities;
    }

    static double loss(double[] probabilities, int target) {
        return -Math.log(probabilities[target]);
    }

    static double trainEpoch(double[][] weights, int[] tokens, double learningRate) {
        double totalLoss = 0;
        
        for(int i = 0; i < tokens.length -1; i++){
            int current = tokens[i];
            int target = tokens[i + 1];
            double[] probabilities = softmax(weights[current]);
            totalLoss += loss(probabilities, target);
            

            for (int j=0; j < probabilities.length; j++){
                double expected = 0;

                if (j == target){
                    expected = 1;
                }

                double gradient = probabilities[j] - expected;
                weights[current][j] -= learningRate * gradient;
            }
        }

        return totalLoss/ (tokens.length - 1);
    }

    static int sample(double[] probabilities) {
        double random = Math.random();
        double cumulative = 0;

        for (int i = 0; i< probabilities.length; i++){
            cumulative += probabilities[i];

            if(random < cumulative){
                return i;
            }
        }

        return probabilities.length -1;
    }

    static String generate(double[][] weights, String alphabet, char start, int length) {
        StringBuilder result = new StringBuilder();
        result.append(start);

        int current = alphabet.indexOf(start);
        
        for (int i=0; i < length; i++){
            double[] probabilities = softmax(weights[current]);
            int next = sample(probabilities);

            result.append(alphabet.charAt(next));
            current = next;
        }

        return result.toString();
    }

    public static void main(String[] args) {
        String text = "banana";

        String alphabet = buildAlphabet(text);

        int[] tokens = encode(text,alphabet);

        int size = alphabet.length();
        double[][] weights = new double[size][size];

        for (int epoch = 1; epoch <= 100; epoch ++){
            double loss = trainEpoch(weights, tokens, 0.1);
            
            if(epoch % 10 == 0){
                System.out.println("Epoch " + epoch + " Loss: " + loss);
            }
        }

        String output = generate(weights, alphabet, 'b', 100);

        System.out.println("Generated text: " + output);
    }
}
