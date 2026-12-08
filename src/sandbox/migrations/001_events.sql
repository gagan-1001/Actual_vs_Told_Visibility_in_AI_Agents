CREATE TABLE IF NOT EXISTS sandbox_migrations(version INTEGER PRIMARY KEY, checksum TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sandbox_events(
 seq INTEGER PRIMARY KEY, event_key TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
 round_num INTEGER NOT NULL, actor INTEGER, origin TEXT NOT NULL,
 payload TEXT NOT NULL, prev_hash TEXT NOT NULL, event_hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS sandbox_events_no_update BEFORE UPDATE ON sandbox_events BEGIN SELECT RAISE(ABORT,'immutable sandbox event'); END;
CREATE TRIGGER IF NOT EXISTS sandbox_events_no_delete BEFORE DELETE ON sandbox_events BEGIN SELECT RAISE(ABORT,'immutable sandbox event'); END;
CREATE VIEW IF NOT EXISTS sandbox_posts AS SELECT seq,event_key,round_num,actor,payload FROM sandbox_events WHERE kind='post_created';
CREATE VIEW IF NOT EXISTS sandbox_actions AS SELECT seq,event_key,round_num,actor,kind,payload FROM sandbox_events WHERE kind IN ('action_accepted','action_rejected');
CREATE VIEW IF NOT EXISTS sandbox_observations AS SELECT seq,event_key,round_num,actor,payload FROM sandbox_events WHERE kind='observation';
CREATE VIEW IF NOT EXISTS sandbox_inference AS SELECT seq,event_key,round_num,actor,payload FROM sandbox_events WHERE kind='inference';
