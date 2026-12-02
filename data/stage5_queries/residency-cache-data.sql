BEGIN;

CREATE SCHEMA ggqo_stage5_residency_20261130;
CREATE TABLE ggqo_stage5_residency_20261130.cache_region (r_regionkey bigint);
CREATE TRIGGER sync_cache
    AFTER INSERT OR UPDATE OR DELETE ON ggqo_stage5_residency_20261130.cache_region
    FOR EACH ROW
    EXECUTE FUNCTION pgstrom.gpucache_sync_trigger('gpumask=1,cache_size=64MB');

INSERT INTO ggqo_stage5_residency_20261130.cache_region (r_regionkey)
SELECT r_regionkey FROM public.region;
ANALYZE ggqo_stage5_residency_20261130.cache_region;

COMMIT;
