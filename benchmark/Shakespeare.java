package lab;

import java.io.*;
import java.nio.file.*;
import java.util.*;

public class Shakespeare {
    static Matrix[] layers(Transformer t) {
        return new Matrix[]{t.token,t.position,t.query,t.key,t.value,t.up,t.down,t.output};
    }

    public static void main(String[] args) throws IOException {
        String text = Files.readString(Path.of("data/shakespeare.txt"));
        int split = text.length()*9/10;
        String alphabet = Model.buildAlphabet(text.substring(0,split));
        int[] train = Model.encode(text.substring(0,split),alphabet);
        int[] test = Model.encode(text.substring(split),alphabet);
        Transformer model = new Transformer(alphabet,42);
        double[][] baseline = new double[alphabet.length()][alphabet.length()];
        Path checkpoint = Path.of("benchmark/shakespeare.bin");
        if (args.length > 0 && args[0].equals("load")) {
            try (var in = new DataInputStream(Files.newInputStream(checkpoint))) {
                if (!alphabet.equals(in.readUTF())) throw new IOException("Vocabulary mismatch");
                for (Matrix layer : layers(model))
                    for (double[] row : layer.weights)
                        for (int j=0;j<row.length;j++) row[j]=in.readDouble();
                if (in.read()!=-1) throw new IOException("Unexpected checkpoint size");
            }
        } else {
            System.out.printf("Train %d, test %d, alphabet %d%n",train.length,test.length,alphabet.length());
            for (int epoch=1;epoch<=5;epoch++) {
                double loss=model.trainEpoch(train,0.003);
                if (!Double.isFinite(loss)) throw new ArithmeticException("Nonfinite loss");
                double baseLoss=Model.trainEpoch(baseline,train,0.01);
                System.out.printf(Locale.ROOT,"Epoch %d training loss: transformer %.5f, bigram %.5f%n",epoch,loss,baseLoss);
                try (var out = new DataOutputStream(Files.newOutputStream(checkpoint))) {
                    out.writeUTF(alphabet);
                    for (Matrix layer : layers(model))
                        for (double[] row : layer.weights)
                            for (double weight : row) out.writeDouble(weight);
                }
            }
            double sum=0;
            for (int i=1;i<test.length;i++)
                sum+=Model.loss(Model.softmax(baseline[test[i-1]]),test[i]);
            System.out.println("Bigram test perplexity: "+Math.exp(sum/(test.length-1)));
        }
        System.out.println("Transformer test perplexity: "+model.perplexity(test));
        System.out.println(model.generate("ROMEO:\n",240));
    }
}
