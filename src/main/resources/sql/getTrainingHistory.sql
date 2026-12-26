-- TODO Retrieve training runs, newest first.
SELECT id, character_count, epochs, learning_rate, final_loss, created_at
FROM training_history
ORDER BY created_at DESC, id DESC;