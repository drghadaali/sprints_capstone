DROP TABLE IF EXISTS grades;
DROP TABLE IF EXISTS support_tickets;
DROP TABLE IF EXISTS learners;
DROP TABLE IF EXISTS modules;

CREATE TABLE learners (
    learner_id    TEXT PRIMARY KEY,
    cohort_city   TEXT NOT NULL,
    project_score REAL,
    dropped_out   INTEGER NOT NULL CHECK (dropped_out IN (0, 1))
);

CREATE TABLE modules (
    week_number INTEGER PRIMARY KEY,
    module_name TEXT NOT NULL
);

CREATE TABLE grades (
    learner_id  TEXT NOT NULL REFERENCES learners(learner_id),
    week_number INTEGER NOT NULL REFERENCES modules(week_number),
    quiz_score  REAL CHECK (quiz_score BETWEEN 0 AND 100),
    PRIMARY KEY (learner_id, week_number)
);

CREATE TABLE support_tickets (
    ticket_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL REFERENCES learners(learner_id),
    message    TEXT NOT NULL
);

-- Module names are assumptions, the dataset does not include them
INSERT INTO modules VALUES
    (1, 'Python and pandas'),
    (2, 'SQL'),
    (3, 'Machine Learning'),
    (4, 'Deep Learning'),
    (5, 'NLP and Generative AI');

-- QUERIES
-- Dropout rate by city
SELECT cohort_city, COUNT(*) AS learners,
       ROUND(AVG(dropped_out) * 100, 1) AS dropout_pct
FROM learners
GROUP BY cohort_city
ORDER BY dropout_pct DESC;

-- Learners with a low average in weeks 1 to 3
SELECT learner_id, ROUND(AVG(quiz_score), 1) AS early_avg
FROM grades
WHERE week_number <= 3
GROUP BY learner_id
HAVING AVG(quiz_score) < 60
ORDER BY early_avg;


-- Average quiz score per week by dropout status
SELECT g.week_number, l.dropped_out,
       ROUND(AVG(g.quiz_score), 1) AS avg_score,
       COUNT(g.quiz_score) AS quizzes_taken
FROM grades AS g
JOIN learners AS l ON l.learner_id = g.learner_id
GROUP BY g.week_number, l.dropped_out
ORDER BY g.week_number, l.dropped_out;