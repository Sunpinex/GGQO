SELECT count(*), sum(p.day_key)
FROM ggqo_stage5_partition_20261129.calendar AS p
JOIN ggqo_stage5_partition_20261129.calendar AS q ON q.day_key = p.day_key
WHERE p.year_number = 1999 AND q.year_number BETWEEN 1998 AND 1999;
