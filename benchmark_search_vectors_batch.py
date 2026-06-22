import time

from interaction import ElasticsearchBase
from constants import constants

elasticsearch_db = ElasticsearchBase()

dummy_vector = [0.01] * 4096  # VGG19 dimension for v2

start = time.perf_counter()
result = elasticsearch_db.search_vectors_batch(
    indice_name=constants.ELASTICSEARCH_PREFIX,
    organization_id=1,
    version="v2",
    list_query_vector=[dummy_vector],
    selected_cols=["product_id", "original_image"],
)
elapsed = time.perf_counter() - start

responses = result.get("responses", []) if result else []
total_hits = sum(len(r.get("hits", {}).get("hits", [])) for r in responses)

print(f"time={elapsed:.3f}s  total_hits={total_hits}")
