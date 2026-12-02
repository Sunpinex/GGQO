SELECT count(*), sum(pg_column_size(b.payload)::bigint), sum(b.k::bigint) FROM ggqo_stage4_pinned_diag_20261128.probe p JOIN ggqo_stage4_pinned_diag_20261128.build b ON p.k = b.k WHERE b.k <= 700000;
