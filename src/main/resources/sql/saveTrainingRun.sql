-- TODO Save one training run using four JDBC parameters.
INSERT INTO training_history
            (character_count, epochs, learning_rate, final_loss)
    VALUES(?,?,?,?);

