package lab;

import org.springframework.web.bind.annotation.*;
import java.util.List;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;

@RestController
@RequestMapping("/api")
// TODO Wire as a Spring REST controller for one local user.
class ModelController {
    private Transformer activeModel;
    private final ModelRepository repository;

    record TrainingRequest(String text, int epochs, double learningRate) {}
    record GenerationRequest(String prompt, int length) {}
    
    ModelController(ModelRepository repository){
        this.repository = repository;
    }

    @PostMapping("/train")
    // POST /api/train — return one loss per epoch for the chart.
    public synchronized double[] train(@RequestBody TrainingRequest request) {
        String alphabet = Model.buildAlphabet(request.text());
        int[] tokens = Model.encode(request.text(), alphabet);

        Transformer model = new Transformer(alphabet, 42);

        double[] losses = new double[request.epochs()];

        for(int i =0; i< request.epochs(); i++){
            losses[i] = model.trainEpoch(tokens, request.learningRate());
        }

        activeModel = model;
        repository.saveTrainingRun(
            request.text().length(),
            request.epochs(),
            request.learningRate(),
            losses[losses.length - 1]
        );
        
        return losses; 
    }

    @PostMapping("/generate")
    // POST /api/generate — use the latest trained model in memory.
    public synchronized String generate(@RequestBody GenerationRequest request) {
        if(activeModel == null){
            return "Please train a model first.";
        }

        
        return activeModel.generate(request.prompt, request.length);
    }


    @GetMapping("/history")
    // GET /api/history
    List<ModelRepository.TrainingRun> getHistory() {
        return repository.getTrainingHistory();
    }
}
