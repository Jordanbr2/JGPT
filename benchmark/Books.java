package lab;
import java.nio.file.*;
import java.io.*;
import java.util.*;
import java.text.Normalizer;

public class Books {
    static Transformer load(Path file) throws IOException {
        try(var in=new DataInputStream(Files.newInputStream(file))){
            Transformer t=new Transformer(in.readUTF(),42);
            for(Matrix m:Shakespeare.layers(t))
                for(double[] row:m.weights)
                    for(int j=0;j<row.length;j++) row[j]=in.readDouble();
            return t;
        }
    }
    static void save(Transformer t,Path file) throws IOException {
        try(var out=new DataOutputStream(Files.newOutputStream(file))){
            out.writeUTF(t.alphabet);
            for(Matrix m:Shakespeare.layers(t))
                for(double[] row:m.weights)
                    for(double v:row)out.writeDouble(v);
        }
    }
    static void typing(Transformer model,int[] tokens){
        int correct=0, topThree=0, letters=0;
        for(int i=1;i<tokens.length;i++){
            if(!Character.isLetter(model.alphabet.charAt(tokens[i])))continue;
            double[] probs=model.forward(tokens,i);
            int rank=1;
            for(double p:probs)if(p>probs[tokens[i]])rank++;
            if(rank==1)correct++;
            if(rank<=3)topThree++;
            letters++;
        }
        System.out.printf("Letters %d, top one %d, top three %d%n",letters,correct,topThree);
    }
    public static void main(String[] args)throws Exception {
        Path file=Path.of("benchmark/books.bin");
        if(args.length>0 && !args[0].equals("--evaluate")){
            Transformer t=load(file);
            System.out.println(t.generate(args[0],160));
            return;
        }
        Transformer t=load(Path.of("benchmark/shakespeare.bin"));
        List<int[]> chunks=new ArrayList<>();
        StringBuilder validation=new StringBuilder(),test=new StringBuilder();
        for(int id:new int[]{1342,1400,1661,2600,2701,98}){
            String raw=Files.readString(Path.of("data/books/"+id+".txt"));
            String body=raw.substring(raw.indexOf("\n",raw.indexOf("*** START OF")),raw.lastIndexOf("*** END OF"));
            String s=Normalizer.normalize(body,Normalizer.Form.NFD).replaceAll("\\p{M}","")
                .replaceAll("[‘’“”\"]","'").replaceAll("[—–]","-")
                .replaceAll("[^a-zA-Z ,.!?:;'&\\n-]"," ").replaceAll("\\s+"," ").trim();
            int cut=s.length()*95/100, end=s.length()*97/100;
            validation.append(s,cut,end).append(' ');
            test.append(s.substring(end)).append(' ');
            for(int j=0;j<cut;j+=20000)chunks.add(Model.encode(s.substring(j,Math.min(j+20000,cut)),t.alphabet));
        }
        Collections.shuffle(chunks,new Random(42));
        int[] valid=Model.encode(validation.toString(),t.alphabet), held=Model.encode(test.toString(),t.alphabet);
        System.out.println("Train "+chunks.stream().mapToInt(x->x.length).sum()+" validation "+valid.length+" test "+held.length);
        if(args.length>0){
            String sh=Files.readString(Path.of("data/shakespeare.txt"));
            int[] initial=Model.encode(sh.substring(0,sh.length()*9/10),t.alphabet);
            double[][] weights=new double[t.alphabet.length()][t.alphabet.length()];
            for(int i=0;i<5;i++) Model.trainEpoch(weights,initial,.01);
            for(int[] x:chunks)Model.trainEpoch(weights,x,.01);
            double loss=0;
            for(int i=1;i<held.length;i++)
                loss+=Model.loss(Model.softmax(weights[held[i-1]]),held[i]);
            System.out.println("Bigram book test perplexity "+Math.exp(loss/(held.length-1)));
            System.out.println("Original transformer");
            typing(t,held);
            System.out.println("Selected transformer");
            typing(load(file),held);
            return;
        }
        double best=t.perplexity(valid);
        save(t,file);
        System.out.println("Initial validation perplexity "+best);
        int count=0;
        for(int[] x:chunks){
            double rate=.0015*Math.pow(.1,(double)count/chunks.size());
            t.trainEpoch(x,rate);
            if(++count%90==0||count==chunks.size()){
                double score=t.perplexity(valid);
                System.out.println("Chunk "+count+"/"+chunks.size()+" validation perplexity "+score);
                if(score<best){save(t,file);best=score;}
            }
        }
        Transformer original=load(Path.of("benchmark/shakespeare.bin")), winner=load(file);
        System.out.println("Books test, original "+original.perplexity(held)+" selected "+winner.perplexity(held));
        String sh=Files.readString(Path.of("data/shakespeare.txt"));
        System.out.println("Shakespeare test "+winner.perplexity(Model.encode(sh.substring(sh.length()*9/10),t.alphabet)));
        for(String p:new String[]{"Hello, how are you?","The sun was","What is the capital of France?"})System.out.println(winner.generate(p,100));
    }
}
