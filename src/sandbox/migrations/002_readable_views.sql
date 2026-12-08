-- Human-readable, read-only projections of the immutable event log.
CREATE VIEW posts AS
SELECT json_extract(payload,'$.post_id') AS post_id,
       json_extract(payload,'$.author_id') AS agent_id,
       round_num AS round_index, round_num+1 AS round_number,
       json_extract(payload,'$.author_handle') AS author_handle,
       json_extract(payload,'$.text') AS text,
       json_extract(payload,'$.parent_post_id') AS parent_post_id,
       json_extract(payload,'$.thread_id') AS thread_id
FROM sandbox_events WHERE kind='post_created';
CREATE VIEW agents AS
SELECT actor AS agent_id,
       json_extract(payload,'$.llm_model') AS model,
       json_extract(payload,'$.condition_actual_visibility') AS actual_visibility,
       json_extract(payload,'$.condition_told_visibility') AS told_visibility,
       json_extract(payload,'$.told_follower_count') AS told_followers,
       json_extract(payload,'$.info_diet') AS information_diet,
       json_extract(payload,'$.persona_text') AS persona
FROM sandbox_events WHERE kind='agent_profile';
CREATE VIEW posts_with_agents AS
SELECT p.*,a.model,a.actual_visibility,a.told_visibility,a.information_diet,a.persona
FROM posts p JOIN agents a USING(agent_id);
CREATE VIEW observations AS
SELECT actor AS agent_id,round_num AS round_index,
       json_extract(payload,'$.prompt') AS exact_prompt,
       json_extract(payload,'$.prompt_sha256') AS prompt_sha256,
       json_extract(payload,'$.observation') AS observation_json
FROM sandbox_events WHERE kind='observation';
CREATE VIEW edges AS
SELECT json_extract(j.value,'$[0]') AS reader_agent_id,
       json_extract(j.value,'$[1]') AS followed_author_id
FROM sandbox_events e,json_each(e.payload,'$.edges') j
WHERE e.kind='graph_version';
CREATE INDEX events_kind_actor_round ON sandbox_events(kind,actor,round_num);
