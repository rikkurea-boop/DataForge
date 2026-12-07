CREATE TABLE m8_task_counts (
    job_id TEXT NOT NULL REFERENCES worker_jobs(job_id) ON DELETE RESTRICT,
    state TEXT NOT NULL,
    task_count INTEGER NOT NULL CHECK (task_count >= 0),
    PRIMARY KEY (job_id, state)
);
INSERT INTO m8_task_counts SELECT job_id, state, COUNT(*) FROM worker_tasks GROUP BY job_id, state;
CREATE TRIGGER m8_task_count_insert AFTER INSERT ON worker_tasks BEGIN
    INSERT INTO m8_task_counts VALUES (NEW.job_id, NEW.state, 1)
        ON CONFLICT(job_id, state) DO UPDATE SET task_count = task_count + 1;
END;
CREATE TRIGGER m8_task_count_update AFTER UPDATE OF state, job_id ON worker_tasks
WHEN OLD.state <> NEW.state OR OLD.job_id <> NEW.job_id BEGIN
    UPDATE m8_task_counts SET task_count = task_count - 1 WHERE job_id = OLD.job_id AND state = OLD.state;
    INSERT INTO m8_task_counts VALUES (NEW.job_id, NEW.state, 1)
        ON CONFLICT(job_id, state) DO UPDATE SET task_count = task_count + 1;
END;
CREATE TRIGGER m8_task_count_delete AFTER DELETE ON worker_tasks BEGIN
    UPDATE m8_task_counts SET task_count = task_count - 1 WHERE job_id = OLD.job_id AND state = OLD.state;
END;
