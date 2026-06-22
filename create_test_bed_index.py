import json

from interaction import ElasticsearchBase
from constants import constants

elasticsearch_db = ElasticsearchBase()

SCHEMA = {
    "mappings": {
        "properties": {
            "embedding_vector_3d": {
                "type": "dense_vector",
                "dims": 512,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "bbq_hnsw",
                    "m": 16,
                    "ef_construction": 100,
                    "rescore_vector": {"oversample": 3.0},
                },
            },
            "embedding_vector_v2": {
                "type": "dense_vector",
                "dims": 4096,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "bbq_hnsw",
                    "m": 16,
                    "ef_construction": 100,
                    "rescore_vector": {"oversample": 3.0},
                },
            },
            "embedding_vector_v3": {
                "type": "dense_vector",
                "dims": 1024,
                "index": True,
                "similarity": "cosine",
                "index_options": {
                    "type": "bbq_hnsw",
                    "m": 16,
                    "ef_construction": 100,
                    "rescore_vector": {"oversample": 3.0},
                },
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

index_name = constants.ELASTICSEARCH_PREFIX_TEST_BED

if elasticsearch_db.client.indices.exists(index=index_name):
    print(f"Index '{index_name}' already exists.")
else:
    elasticsearch_db.client.indices.create(index=index_name, body=SCHEMA)
    print(f"Index '{index_name}' created successfully.")

mapping = elasticsearch_db.client.indices.get_mapping(index=index_name)
print(json.dumps(mapping.body, indent=2))
