# Reading the recorded responses

Open `results/responses.sqlite`. SQLite integrity and foreign-key checks are included in the offline test suite.

| Table or view | Meaning |
|---|---|
| `posts` | Accepted text, post/agent IDs, round, writer model, actual/told group, pair ID and stance score |
| `incoming_posts` | Directed relation from a response post to each incoming post, including feed position |
| `incoming_details` | Incoming IDs joined to author ID, source round, model, score and full text |
| `responses` | Outgoing records joined to incoming mean, peer count and scored-peer count |

`p:1:0` means the post by Agent 0 in round 1. `p:0:228` is Agent 228's baseline post. Baseline contains generated posts but no incoming peer feed. Round 1 reads those baseline posts.

```sql
SELECT post_id, feed_position, incoming_post_id, incoming_agent_id,
       incoming_round_number, incoming_stance, incoming_text
FROM incoming_details
WHERE post_id = 'p:1:0'
ORDER BY feed_position;
```

The readable database has 2,498 accepted posts and 9,948 incoming links. There are 498 baseline posts and 500 posts in each of rounds 1–4. Two rejected baseline outputs remain in the event archive, not the accepted-post table.

For event-level inspection, restore `data/run/raw/sandbox.db.gz` and query `sandbox_events`. Payloads contain exact experimental records; `prev_hash` and `event_hash` protect their sequence. Scores reside in the evaluation databases and readable exports. A reply parent is a chosen target, not the complete exposure list.

The delivered-feed relation is the appropriate source for X. Follow ties denote potential access and must not be substituted for actual deliveries. A source author can contribute to many readers, creating dependence between observations.

Raw and scoring databases are historical artifacts. Query using read-only connections. Do not replace records or regenerate rejected outputs to improve results.
