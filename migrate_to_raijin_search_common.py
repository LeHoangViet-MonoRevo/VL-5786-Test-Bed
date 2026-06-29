"""
Migrate raijin_search_indexer → raijin_search_common

Steps:
  1. Aggregate unique organization_id values from the source index.
  2. Create raijin_search_common with num_shards = len(unique_orgs).
  3. Reindex all documents, setting _routing = organization_id on each doc.
  4. Verify doc counts match.

Usage:
  # reads from .env automatically, or override via env vars:
  ELASTICSEARCH_ADDRESSES=http://localhost:9200 python scripts/migrate_to_raijin_search_common.py

  # dry-run (discover only, no writes):
  DRY_RUN=1 python scripts/migrate_to_raijin_search_common.py
"""

import os
import sys
import time

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

# Make the app package importable (same pattern as rebalance_shards.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.service.shard_manager.es_routing import find_collision_free_shards  # noqa: E402

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ES_ADDRESSES = os.getenv("ELASTICSEARCH_ADDRESSES", "http://es.dev.local:9200")
ES_USERNAME = os.getenv("ELASTICSEARCH_USERNAME", "")
ES_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD", "")

SOURCE_INDEX = "raijin_search_indexer"
# DEST_INDEX is an *alias* (the name the app uses via ELASTICSEARCH_PREFIX);
# BACKING_INDEX is the concrete index it points at. The shard rebalancer later
# creates _v2, _v3, ... and repoints the alias with zero downtime.
DEST_INDEX = "raijin_search_common"
BACKING_INDEX = f"{DEST_INDEX}_v1"

# Spare ("backup") shards created on top of the current org count, so there is
# free capacity for new customers from day one. Mirrors the rebalancer's
# SHARD_REBALANCE_BUFFER (default 10): e.g. 100 orgs -> 110 shards.
SHARD_BUFFER = int(os.getenv("SHARD_REBALANCE_BUFFER", 10))

DRY_RUN = os.getenv("DRY_RUN", "0").strip() in ("1", "true", "yes")

# Mapping mirrors create_indice() in interaction.py — dims are hardcoded to
# match the model constants (vgg19=4096, phash=1024, pointnet2=512).
INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "embedding_vector_3d": {
                "type": "dense_vector",
                "dims": 512,
                "index": True,
                "similarity": "cosine",
                "index_options": {"type": "bbq_hnsw", "m": 16, "ef_construction": 100},
            },
            "embedding_vector_v2": {
                "type": "dense_vector",
                "dims": 4096,
                "index": True,
                "similarity": "cosine",
                "index_options": {"type": "bbq_hnsw", "m": 16, "ef_construction": 100},
            },
            "embedding_vector_v3": {
                "type": "dense_vector",
                "dims": 1024,
                "index": True,
                "similarity": "cosine",
                "index_options": {"type": "bbq_hnsw", "m": 16, "ef_construction": 100},
            },
            "images_paths": {
                "type": "text",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
            },
            "number_objects": {"type": "long"},
            "organization_id": {"type": "long"},
            "original_image": {
                "type": "text",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
            },
            "path": {
                "type": "text",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
            },
            "product_id": {"type": "long"},
            "version": {
                "type": "text",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
            },
        }
    }
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def connect() -> Elasticsearch:
    kwargs = {}
    if ES_USERNAME:
        kwargs["basic_auth"] = (ES_USERNAME, ES_PASSWORD)
    es = Elasticsearch(ES_ADDRESSES, request_timeout=120, **kwargs)
    if not es.ping():
        print(f"ERROR: cannot reach Elasticsearch at {ES_ADDRESSES}")
        sys.exit(1)
    print(f"Connected to {ES_ADDRESSES}")
    return es


def discover_orgs(es: Elasticsearch) -> dict[str, int]:
    """Return {organization_id: doc_count} for every org in SOURCE_INDEX."""
    if not es.indices.exists(index=SOURCE_INDEX):
        print(f"ERROR: source index '{SOURCE_INDEX}' does not exist")
        sys.exit(1)

    # Paginate the terms aggregation in case there are many orgs (>10k).
    all_orgs: dict[str, int] = {}
    after_key = None

    while True:
        agg_body: dict = {
            "size": 0,
            "aggs": {
                "orgs": {
                    "composite": {
                        "size": 1000,
                        "sources": [{"org": {"terms": {"field": "organization_id"}}}],
                    }
                }
            },
        }
        if after_key:
            agg_body["aggs"]["orgs"]["composite"]["after"] = after_key

        resp = es.search(index=SOURCE_INDEX, body=agg_body)
        buckets = resp["aggregations"]["orgs"]["buckets"]

        for bucket in buckets:
            all_orgs[bucket["key"]["org"]] = bucket["doc_count"]

        if len(buckets) < 1000:
            break
        after_key = buckets[-1]["key"]

    return all_orgs


def create_dest_index(es: Elasticsearch, num_shards: int) -> None:
    if es.indices.exists_alias(name=DEST_INDEX) or es.indices.exists(index=BACKING_INDEX):
        print(
            f"WARNING: '{DEST_INDEX}' alias / '{BACKING_INDEX}' already exists — skipping creation"
        )
        return
    if es.indices.exists(index=DEST_INDEX):
        print(
            f"ERROR: '{DEST_INDEX}' exists as a concrete index, which collides with the "
            f"alias name. Delete or rename it before running this migration."
        )
        sys.exit(1)

    body = {
        "settings": {
            "number_of_shards": num_shards,
            "number_of_replicas": 1,
        },
        **INDEX_MAPPING,
    }
    es.indices.create(index=BACKING_INDEX, body=body)
    es.indices.update_aliases(
        body={"actions": [{"add": {"index": BACKING_INDEX, "alias": DEST_INDEX}}]}
    )
    print(f"Created '{BACKING_INDEX}' with {num_shards} shards, aliased as '{DEST_INDEX}'")


def reindex(es: Elasticsearch) -> dict:
    """
    Run ES Reindex API synchronously.
    Each document gets _routing = organization_id so all docs of one org
    land on the same shard.
    """
    body = {
        "source": {"index": SOURCE_INDEX},
        "dest": {"index": BACKING_INDEX},
        "script": {
            "lang": "painless",
            "source": (
                "if (ctx._source.organization_id != null) {"
                " ctx._routing = String.valueOf(ctx._source.organization_id);"
                " }"
            ),
        },
    }
    # wait_for_completion=True blocks until done; fine for a one-shot migration.
    # For very large indices consider wait_for_completion=False and poll the task.
    resp = es.reindex(body=body, wait_for_completion=True, refresh=True)
    return resp


def verify(es: Elasticsearch, expected_total: int) -> bool:
    es.indices.refresh(index=BACKING_INDEX)
    dest_count = es.count(index=BACKING_INDEX)["count"]
    ok = dest_count == expected_total
    status = "OK" if ok else "MISMATCH"
    print(f"\nVerification [{status}]: source={expected_total}  dest={dest_count}")
    return ok


def print_shard_distribution(es: Elasticsearch) -> None:
    shards = es.cat.shards(index=BACKING_INDEX, h="shard,docs,store", format="json")
    print("\nShard distribution in destination index:")
    print(f"  {'shard':>6}  {'docs':>10}  {'store':>10}")
    for s in sorted(shards, key=lambda x: int(x["shard"])):
        print(f"  {s['shard']:>6}  {s.get('docs') or '0':>10}  {s.get('store') or '?':>10}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    if DRY_RUN:
        print("=== DRY RUN MODE — no writes will be performed ===\n")

    es = connect()

    # ---- Step 1: Discover ----
    print(f"\n[1/4] Discovering unique org_ids in '{SOURCE_INDEX}'...")
    orgs = discover_orgs(es)
    num_orgs = len(orgs)
    total_docs = sum(orgs.values())

    # Routing keys are the string form of each org_id — matches the painless
    # script that sets ctx._routing = String.valueOf(organization_id).
    routing_keys = [str(org_id) for org_id in orgs.keys()]
    start = num_orgs + SHARD_BUFFER
    num_shards = find_collision_free_shards(routing_keys, start=start, cap=start + 50)
    if num_shards == -1:
        print(f"  WARNING: no collision-free shard count found in [{start}, {start + 50}]; using {start}")
        num_shards = start

    print(f"\n  Found {num_orgs} unique orgs, {total_docs} total documents")
    print(f"  Will create {num_shards} shards ({num_orgs} orgs + {num_shards - num_orgs} spare, collision-free)")
    print(f"\n  {'organization_id':<40}  {'doc_count':>10}")
    print("  " + "-" * 52)
    for org_id, count in sorted(orgs.items(), key=lambda x: -x[1]):
        print(f"  {org_id:<40}  {count:>10}")

    if DRY_RUN:
        print(f"\nDry run complete. Would create '{DEST_INDEX}' with {num_shards} shards.")
        return

    if num_orgs == 0:
        print("\nERROR: no documents found in source index — aborting")
        sys.exit(1)

    # ---- Confirm ----
    print("\nAbout to:")
    print(f"  • Create '{DEST_INDEX}' with {num_shards} shards")
    print(f"  • Reindex {total_docs} documents from '{SOURCE_INDEX}'")
    answer = input("\nProceed? [y/N] ").strip().lower()
    if answer != "y":
        print("Aborted.")
        sys.exit(0)

    # ---- Step 2: Create ----
    print(f"\n[2/4] Creating destination index '{DEST_INDEX}'...")
    create_dest_index(es, num_shards=num_shards)

    # ---- Step 3: Reindex ----
    print("\n[3/4] Reindexing (this may take a while for large indices)...")
    t0 = time.time()
    result = reindex(es)
    elapsed = time.time() - t0

    created = result.get("created", 0)
    updated = result.get("updated", 0)
    failures = result.get("failures", [])
    print(
        f"  Done in {elapsed:.1f}s — created={created}, updated={updated}, failures={len(failures)}"
    )

    if failures:
        print(f"\nERROR: {len(failures)} failures during reindex:")
        for f in failures[:10]:
            print(f"  {f}")
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more")

    # ---- Step 4: Verify ----
    print("\n[4/4] Verifying document counts...")
    verify(es, expected_total=total_docs)
    print_shard_distribution(es)

    print(
        f"""
Done. Next step — update the constant in app/core/constants.py:

    ELASTICSEARCH_PREFIX: str = "{DEST_INDEX}"
"""
    )


if __name__ == "__main__":
    main()
