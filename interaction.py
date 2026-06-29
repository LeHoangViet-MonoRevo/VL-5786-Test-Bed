from datetime import datetime
from typing import Dict, List, Optional

from elasticsearch.helpers import BulkIndexError, bulk

import logger
from connection import es_client
from constants import constants
from search_updater_constants import search_updater_constants
from vector_db import VectorDataBaseInteraction

logger = logger.get_logger(logger_name="ELASTICSEARCH_DB")


class ElasticsearchBase(VectorDataBaseInteraction):
    def __init__(self):
        self.client = es_client
        self._existing_indices_cache = set()

    @staticmethod
    def _hydrate_vector_fields(response):
        """
        Backward-compatible vector recovery across ES versions.

        ES <= 8.x kept ``dense_vector`` values inside ``_source``; ES 9.x
        excludes them and returns them only through the response ``fields``
        block. To support both, merge any field that is *missing* from
        ``_source`` back into it. Keys already present in ``_source`` (the
        old behaviour) are left untouched, so existing indices keep working.
        """
        if not response:
            return response

        for hit in response.get("hits", {}).get("hits", []):
            retrieved = hit.get("fields") or {}
            src = hit.setdefault("_source", {})
            for key, value in retrieved.items():
                if key not in src:
                    src[key] = value

        return response

    def search_vector(
        self,
        indice_name,
        organization_id,
        version,
        query_vector,
        number_retrieval_vector=100,
        selected_cols=["product_id", "original_image"],
    ):
        try:
            field_embedding_vector_name = f"embedding_vector_{version}"
            logger.info(f"{field_embedding_vector_name = }")
            results = self.client.search(
                index=indice_name,
                body={
                    "size": number_retrieval_vector,
                    "_source": selected_cols,
                    "query": {
                        "script_score": {
                            "query": {
                                "bool": {
                                    "filter": [
                                        {"term": {"version": str(version)}},
                                        {
                                            "term": {
                                                "organization_id": str(organization_id)
                                            }
                                        },
                                    ]
                                }
                            },
                            "script": {
                                "source": f"dotProduct(params.query_vector, '{field_embedding_vector_name}')",
                                "params": {"query_vector": query_vector},
                            },
                        }
                    },
                },
                routing=search_updater_constants.create_routing(organization_id),
            )

            return results
        except Exception as e:
            logger.error(f"Failed to search data from indice {indice_name}. Reason {e}")

    def search_vectors_batch(
        self,
        indice_name,
        organization_id,
        version,
        list_query_vector,
        number_retrieval_vector=100,
        selected_cols=["product_id", "original_image"],
        terminate_after: int | None = None,
    ):
        field_embedding_vector_name = f"embedding_vector_{version}"
        routing = search_updater_constants.create_routing(organization_id)

        body = []

        for query_vector in list_query_vector:
            header = {"index": indice_name, "routing": routing}

            query = {
                "size": number_retrieval_vector,
                "_source": selected_cols,
                "query": {
                    "script_score": {
                        "query": {
                            "bool": {
                                "filter": [
                                    {"term": {"version": str(version)}},
                                    {"term": {"organization_id": str(organization_id)}},
                                ]
                            }
                        },
                        "script": {
                            "source": f"dotProduct(params.query_vector, '{field_embedding_vector_name}')",
                            "params": {"query_vector": query_vector},
                        },
                    }
                },
                **(
                    {"terminate_after": terminate_after}
                    if terminate_after is not None
                    else {}
                ),
            }

            body.append(header)
            body.append(query)

        results = self.client.msearch(
            body=body,
            filter_path=["responses.hits.hits._source", "responses.hits.hits._score"],
        )
        return results

    def search_vectors_batch_hnsw(
        self,
        indice_name,
        organization_id,
        version,
        list_query_vector,
        number_retrieval_vector=100,
        selected_cols=["product_id", "original_image"],
        num_candidates: int | None = None,
    ):
        """
        Same as ``search_vectors_batch`` but uses the approximate HNSW kNN
        search instead of a brute-force ``script_score`` scan.

        The ``embedding_vector_{version}`` fields are mapped as indexed
        ``dense_vector`` with ``dot_product`` similarity, so Elasticsearch
        serves these queries from the prebuilt HNSW graph. ``num_candidates``
        controls the accuracy/speed trade-off (higher = more accurate, slower);
        it defaults to ``max(number_retrieval_vector, 100)``.
        """
        field_embedding_vector_name = f"embedding_vector_{version}"
        routing = search_updater_constants.create_routing(organization_id)

        if num_candidates is None:
            num_candidates = max(number_retrieval_vector, 100)
        num_candidates = max(num_candidates, number_retrieval_vector)

        body = []

        for query_vector in list_query_vector:
            header = {"index": indice_name, "routing": routing}

            query = {
                "size": number_retrieval_vector,
                "_source": selected_cols,
                "knn": {
                    "field": field_embedding_vector_name,
                    "query_vector": query_vector,
                    "k": number_retrieval_vector,
                    "num_candidates": num_candidates,
                    "filter": [
                        {"term": {"version": str(version)}},
                        {"term": {"organization_id": str(organization_id)}},
                    ],
                },
            }

            body.append(header)
            body.append(query)

        results = self.client.msearch(
            body=body,
            filter_path=["responses.hits.hits._source", "responses.hits.hits._score"],
        )
        return results

    def search_vector_w_filters(
        self,
        indice_name,
        query_vector,
        number_retrieval_vector=100,
        search_field: str = "embedding_vector",
        filters: Optional[List[Dict]] = None,
        selected_cols=["product_id", "original_image"],
        vector_method: str = "l2",  # "cosine", "dot", "l2"
        score_threshold: float | None = None,
        routing: str | None = None,
    ):
        try:
            if filters is None:
                filters = []

            # Map method to Elasticsearch script
            if vector_method == "cosine":
                script_source = (
                    f"cosineSimilarity(params.query_vector, '{search_field}') + 1.0"
                )
            elif vector_method == "dot":
                script_source = f"dotProduct(params.query_vector, '{search_field}')"
            elif vector_method == "l2":
                script_source = (
                    f"1 / (1 + l2norm(params.query_vector, '{search_field}'))"
                )
            else:
                raise ValueError(f"Unknown vector_method: {vector_method}")

            query_body = {
                "size": number_retrieval_vector,
                "_source": selected_cols,
                # Backward compatible: ES 9 drops dense_vector from _source,
                # so also request the columns via `fields`; _hydrate_vector_fields
                # merges them in only when missing from _source.
                "fields": selected_cols,
                "query": {
                    "script_score": {
                        "query": {"bool": {"filter": filters}},
                        "script": {
                            "source": script_source,
                            "params": {"query_vector": query_vector},
                        },
                    }
                },
            }

            # 🔥 Apply threshold
            if score_threshold is not None:
                query_body["min_score"] = score_threshold

            results = self.client.search(
                index=indice_name, body=query_body, routing=routing
            )
            return self._hydrate_vector_fields(results)

        except Exception as e:
            logger.error(f"Failed to search data from indice {indice_name}. Reason {e}")
            return None

    def find(
        self,
        indice_name,
        field_name=None,
        value=None,
        query=None,
        routing_field=None,
        size=10000,
        fields=None,
    ):
        if query is None and field_name is not None and value is not None:
            if isinstance(value, (list, tuple, set)):
                query = {"query": {"terms": {field_name: list(value)}}}
            else:
                query = {"query": {"term": {field_name: value}}}

        # Backward compatible: request dense_vector columns via `fields` so
        # they are recoverable on ES 9 (no-op on older indices).
        if fields is not None and query is not None:
            query.setdefault("fields", fields)

        logger.info(f"query ES with command {query}, routing={routing_field}")

        try:
            response = self.client.search(
                index=indice_name, body=query, size=size, routing=routing_field
            )
            logger.info(f"Query '{indice_name}' Successfully.")
            return self._hydrate_vector_fields(response)
        except Exception as e:
            logger.error(f"Failed to query data from indice {indice_name}. Reason {e}")
            raise

    def insert_vector(self, index_name, document_id):
        pass

    def create_indice(self, indice_name, body=None):
        if body == None:
            body = {
                "mappings": {
                    "properties": {
                        "version": {"type": "keyword"},
                        "organization_id": {"type": "keyword"},
                        "product_id": {"type": "keyword"},
                        "images_paths": {"type": "keyword"},
                        "original_image": {"type": "keyword"},
                        "number_objects": {"type": "integer"},
                        "embedding_vector_v2": {
                            "type": "dense_vector",
                            "dims": constants.FEATURE_EXTRACT_DIMS_DICT[
                                constants.MODEL_EXTRACTION_DICT["v2"]
                            ],
                            "index": True,
                            "similarity": "dot_product",
                        },
                        "embedding_vector_v3": {
                            "type": "dense_vector",
                            "dims": constants.FEATURE_EXTRACT_DIMS_DICT[
                                constants.MODEL_EXTRACTION_DICT["v3"]
                            ],
                            "index": True,
                            "similarity": "dot_product",
                        },
                        "embedding_vector_3d": {
                            "type": "dense_vector",
                            "dims": constants.FEATURE_EXTRACT_DIMS_DICT[
                                constants.MODEL_EXTRACTION_DICT["3d"]
                            ],
                            "index": True,
                            "similarity": "dot_product",
                        },
                    }
                }
            }
        try:
            self.client.indices.create(index=indice_name, body=body)
        except Exception as e:
            logger.error(
                f"Failed to create indice {indice_name} from Elasticsearch. Reason {e}"
            )

    def check_indice_existance_noncache(self, indice_name, create=False, body=None):
        """
        Check if an Elasticsearch index exists without using cache.
        """
        try:
            if self.client.indices.exists(index=indice_name):
                logger.info(f"✅ Index '{indice_name}' exists.")
                return True
            else:
                logger.info(f"❌ Index '{indice_name}' does not exist.")
                if create:
                    self.create_indice(indice_name=indice_name, body=body)
                    return True
                return False
        except Exception as e:
            logger.error(f"Failed to fetch data from Elasticsearch. Reason {e}")
            return False

    def check_indice_existance(self, indice_name, create=False, body=None):
        """
        Check if an Elasticsearch index exists, using an in-memory cache to avoid repeated ES calls.

        ⚠️ Caveats:
        - Cache is never invalidated during process lifetime.
        - Assumes indices are not deleted after creation.
        - If an index is manually deleted externally, this may return True incorrectly.
        - Subsequent ES operations may fail due to stale cache.
        """
        try:
            # 🚀 Fast path: cache hit
            if indice_name in self._existing_indices_cache:
                return True

            # 🐢 Slow path: ES call
            if self.client.indices.exists(index=indice_name):
                logger.info(f"✅ Index '{indice_name}' exists.")
                self._existing_indices_cache.add(indice_name)
                return True

            logger.info(f"❌ Index '{indice_name}' does not exist.")

            if create:
                self.create_indice(indice_name=indice_name, body=body)
                self._existing_indices_cache.add(indice_name)
                return True

            return False

        except Exception as e:
            logger.error(f"Failed to fetch data from Elasticsearch. Reason {e}")
            return False

    def bulk_insert_vector(
        self, indice_name, docs, overwrite=True, id_column=None, refresh=False
    ):
        if not overwrite:
            _op_type = "create"
        else:
            _op_type = "index"
        actions = []
        for doc in docs:
            routing = doc.pop("routing", None)
            action = {"_op_type": _op_type, "_index": indice_name, "_source": doc}
            if routing:
                action["_routing"] = routing
            if id_column and id_column in doc:
                action["_id"] = doc[
                    id_column
                ]  # Only set _id if id_column is defined and exists
            actions.append(action)
        try:
            success, failed = bulk(
                self.client,
                actions,
                stats_only=True,
                chunk_size=500,
                request_timeout=60,
                refresh=refresh,
            )
            logger.info(f"✅ Indexed: {success}, ❌ Failed: {failed}")
        except BulkIndexError as e:
            logger.error("❌ Bulk index error:")
            for err in e.errors:
                logger.error(err)

    def bulk_delete(self, indice_name, key, value):
        try:
            response = self.client.delete_by_query(
                index=indice_name, body={"query": {"terms": {key: value}}}
            )
        except Exception as e:
            logger.error(f"❌ ES delete error: {e}")

    def bulk_delete_set_conditions(self, indice_name, set_of_condition):
        try:
            if not set_of_condition:
                return False
            should_conditions = []
            routing_values = set()
            for cond in set_of_condition:
                must_conditions = []
                for key, value in cond.items():
                    if key == "routing":
                        routing_values.add(value)
                        continue
                    must_conditions.append({"term": {key: str(value)}})
                should_conditions.append({"bool": {"must": must_conditions}})
            body = {
                "query": {
                    "bool": {"should": should_conditions, "minimum_should_match": 1}
                }
            }
            routing_param = ",".join(routing_values) if routing_values else None
            response = self.client.delete_by_query(
                index=indice_name,
                body=body,
                routing=routing_param,
                refresh=True,
                conflicts="proceed",
            )
            return response
        except Exception as e:
            logger.error(f"❌ ES delete error: {e}")

    def bulk_update(self, indice_name, docs, id_column="object_id"):
        actions = []
        for doc in docs:
            doc_id = doc.get(id_column)
            action = {
                "_op_type": "update",
                "_index": indice_name,
                "_id": doc_id,
                "doc": doc,
                "doc_as_upsert": True,
            }
            actions.append(action)

        try:
            success, failed = bulk(
                self.client,
                actions,
                stats_only=True,
                chunk_size=500,
                request_timeout=60,
            )
            logger.info(f"✅ Indexed: {success}, ❌ Failed: {failed}")
        except BulkIndexError as e:
            logger.info("❌ Bulk index error:")
            for err in e.errors:
                logger.info(err)

    def remove_physical_id_from_neutralisations_in_rocchio(
        self,
        physical_id: int,
        org_id: Optional[int] = None,
    ) -> Dict:
        """
        Remove entries in neutralisations where physical_id == given physical_id.
        """

        if not self.check_indice_existance(
            indice_name=constants.ROCCHIO_HISTORY_PHYSICAL_OBJECT
        ):
            return

        query = {
            "bool": {
                "must": [
                    {
                        "nested": {
                            "path": "neutralisations",
                            "query": {
                                "term": {"neutralisations.physical_id": physical_id}
                            },
                        }
                    }
                ]
            }
        }

        if org_id is not None:
            query["bool"]["must"].append({"term": {"org_id": str(org_id)}})

        body = {
            "query": query,
            "script": {
                "lang": "painless",
                "source": """
                    if (ctx._source.containsKey('neutralisations')) {
                        ctx._source.neutralisations.removeIf(
                            n -> n.physical_id == params.physical_id
                        );
                    }
                """,
                "params": {"physical_id": physical_id},
            },
        }

        return self.client.update_by_query(
            index=constants.ROCCHIO_HISTORY_PHYSICAL_OBJECT,
            body=body,
            refresh=True,
            conflicts="proceed",
        )

    def remove_physical_id_from_cluster(
        self,
        indice_name: str,
        physical_id: int,
        org_id: Optional[int] = None,
    ) -> Dict:
        """
        Remove a physical_id from the physical_ids list in documents.
        If the list becomes empty after removal, keep the document.
        """
        try:
            query_filters = [{"term": {"physical_ids": int(physical_id)}}]
            if org_id is not None:
                query_filters.append({"term": {"org_id": str(org_id)}})

            response = self.client.update_by_query(
                index=indice_name,
                refresh=True,
                conflicts="proceed",  # skip version conflicts, don't abort the whole operation
                body={
                    "query": {"bool": {"filter": query_filters}},
                    "script": {
                        "lang": "painless",
                        "source": """
                            ctx._source.physical_ids.removeIf(
                                pid -> pid == params.physical_id
                            );
                            ctx._source.updated_at = params.now;
                        """,
                        "params": {
                            "physical_id": physical_id,
                            "now": datetime.utcnow().isoformat(),
                        },
                    },
                },
            )

            updated = response.get("updated", 0)
            deleted = response.get("deleted", 0)
            logger.info(
                f"✅ Removed physical_id {physical_id}: "
                f"updated={updated}, deleted={deleted}"
            )
            return response

        except Exception as e:
            logger.error(
                f"❌ Failed to remove physical_id {physical_id} from {indice_name}. Reason: {e}"
            )

    def find_closest_cluster_and_append_physical_id(
        self,
        indice_name: str,
        embedding_vector: List[float],
        physical_id: int,
        org_id: int,
        version: str,
        similarity_threshold: float = 0.98,
    ) -> Dict:
        """
        Find the closest cluster based on embedding vector and append physical_id to it.
        If no cluster is found above the threshold, create a new cluster.
        """
        try:
            if version == "v3":
                embedding_field = "embedding_vector_2d"
            elif version == "3d":
                embedding_field = "embedding_vector_3d"
            else:
                raise ValueError(f"Invalid version '{version}', expected 'v3' or '3d'")

            # Only fetch _id — we no longer need physical_ids client-side.
            response = self.search_vector_w_filters(
                indice_name=indice_name,
                query_vector=embedding_vector,
                number_retrieval_vector=1,
                search_field=embedding_field,
                filters=[
                    {"term": {"org_id": str(org_id)}},
                    {"term": {"version": version}},
                ],
                selected_cols=["_id"],  # ← was ["physical_ids"], saves transfer
                vector_method="l2",
                score_threshold=similarity_threshold,
            )

            if response and response.get("hits", {}).get("hits"):
                doc_id = response["hits"]["hits"][0]["_id"]

                # Atomic server-side append via Painless script.
                # Avoids: fetch physical_ids → mutate in Python → send full list back.
                # Also handles the duplicate-check and the updated_at stamp in one trip.
                self.client.update(
                    index=indice_name,
                    id=doc_id,
                    body={
                        "script": {
                            "lang": "painless",
                            "source": """
                                if (ctx._source.physical_ids == null) {
                                    ctx._source.physical_ids = [params.pid];
                                } else if (!ctx._source.physical_ids.contains(params.pid)) {
                                    ctx._source.physical_ids.add(params.pid);
                                } else {
                                    ctx.op = 'none';   // no-op: skip write entirely
                                }
                                if (ctx.op != 'none') {
                                    ctx._source.updated_at = params.now;
                                }
                            """,
                            "params": {
                                "pid": physical_id,
                                "now": datetime.utcnow().isoformat(),
                            },
                        }
                    },
                    retry_on_conflict=3,  # handles concurrent writers on the same doc
                )
                logger.info(
                    f"✅ Appended physical_id {physical_id} to cluster {doc_id}"
                )

            else:
                now = datetime.utcnow().isoformat()
                doc_body = {
                    embedding_field: embedding_vector,
                    "version": version,
                    "org_id": str(org_id),
                    "physical_ids": [physical_id],
                    "created_at": now,
                    "updated_at": now,
                }
                # Drop refresh="wait_for" — avoids blocking the shard refresh cycle.
                # Call client.indices.refresh() explicitly only where consistency is required.
                create_resp = self.client.index(
                    index=indice_name,
                    document=doc_body,
                )
                logger.info(
                    f"✅ Created new cluster {create_resp['_id']} with physical_id {physical_id}"
                )

        except Exception as e:
            logger.error(
                f"❌ Failed to find/append cluster for physical_id {physical_id}. Reason: {e}"
            )


elasticsearch_db = ElasticsearchBase()
