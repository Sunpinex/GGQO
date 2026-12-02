SELECT count(*), sum(p.day_key)
FROM ggqo_stage5_partition_20261129.calendar AS p
WHERE p.year_number BETWEEN 1998 AND 1999;
