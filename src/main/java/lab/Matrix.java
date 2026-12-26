package lab;

class Matrix {
    double[][] weights;
    double[][] weight_gradients;

    // 1. Multiply matching entries and add the products.
    static double dotProduct(double[] a, double[] b) {
        double sum = 0;
        for(int i=0; i< a.length; i++){
            sum+= a[i] * b[i];
        }

        return sum;
    }

    // 2. Allocate both arrays and initialize the weights randomly.
    Matrix(int rows, int columns, java.util.Random random) {
        weights = new double [rows][columns];
        weight_gradients = new double [rows][columns];

        for(int i = 0; i< rows; i++){
            for(int j = 0; j< columns; j++){
                weights[i][j] = random.nextGaussian() / Math.sqrt(columns);
            }
        }
    }

    // 3. Multiply this matrix by a vector.
    double[] multiply(double[] input) {
        double[] output = new double [weights.length];
        
        for(int i = 0; i < weights.length; i++){
            output[i] = dotProduct(weights[i], input);
        }
        
        return output;
    }

    // 4. Accumulate weight gradients and return the input gradient.
    double[] backward(double[] input, double[] outputGradient) {
        double[] inputGradient = new double[input.length];

        for (int i = 0; i< weights.length; i++){
            for(int j = 0; j< input.length; j++){
                weight_gradients[i][j] += outputGradient[i] * input[j];

                inputGradient[j] += weights[i][j] * outputGradient[i];
            }
        }

        return inputGradient;
    }

    // 5. Apply gradient descent and clear the accumulated gradients.
    void update(double learningRate) {
        for(int i = 0; i< weights.length; i++){
            for(int j=0 ; j< weights[i].length; j++){
                weights[i][j] -= weight_gradients[i][j] * learningRate;
                weight_gradients[i][j] = 0;
            }
        }


    }
}
