package lab;

import java.time.LocalDateTime;
import java.util.List;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import org.springframework.core.io.ClassPathResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;

// TODO Use Spring JDBC and file-backed H2 for run summaries.
@Repository
class ModelRepository {
    record TrainingRun(long id, int characterCount, int epochs,
                       double learningRate, double finalLoss, LocalDateTime createdAt) {}


    private final JdbcTemplate jdbc;

    private final String saveTrainingRunSql;
    private final String getTrainingHistorySql;

    ModelRepository(JdbcTemplate jdbc) throws IOException {
        this.jdbc = jdbc;
        saveTrainingRunSql = new ClassPathResource("sql/saveTrainingRun.sql")
                .getContentAsString(StandardCharsets.UTF_8);
        getTrainingHistorySql = new ClassPathResource("sql/getTrainingHistory.sql")
                .getContentAsString(StandardCharsets.UTF_8);
    }

    void saveTrainingRun(int characterCount, int epochs, double learningRate, double finalLoss) {
        jdbc.update(saveTrainingRunSql, characterCount, epochs, learningRate, finalLoss);
    }

    List<TrainingRun> getTrainingHistory() {
        return jdbc.query(getTrainingHistorySql, 
        (rs, rowNum) ->
        new TrainingRun(
            rs.getLong("id"),
            rs.getInt("character_count"),
            rs.getInt("epochs"),
            rs.getDouble("learning_rate"),
            rs.getDouble("final_loss"),
            rs.getTimestamp("created_at").toLocalDateTime()
        ));


    }
}
