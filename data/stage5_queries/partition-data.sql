BEGIN;

CREATE SCHEMA ggqo_stage5_partition_20261129;
CREATE TABLE ggqo_stage5_partition_20261129.calendar (
    day_key integer NOT NULL,
    year_number integer NOT NULL
) PARTITION BY RANGE (year_number);
CREATE TABLE ggqo_stage5_partition_20261129.calendar_1998
    PARTITION OF ggqo_stage5_partition_20261129.calendar
    FOR VALUES FROM (1998) TO (1999);
CREATE TABLE ggqo_stage5_partition_20261129.calendar_1999
    PARTITION OF ggqo_stage5_partition_20261129.calendar
    FOR VALUES FROM (1999) TO (2000);

INSERT INTO ggqo_stage5_partition_20261129.calendar (day_key, year_number)
SELECT d_date_sk, d_year FROM public.date_dim WHERE d_year IN (1998, 1999);
ANALYZE ggqo_stage5_partition_20261129.calendar;

COMMIT;
