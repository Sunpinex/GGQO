SELECT sum(r.r_regionkey)
FROM ggqo_stage5_residency_20261130.cache_region AS r
WHERE r.r_regionkey >= 0;
