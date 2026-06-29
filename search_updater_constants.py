from constants import constants


class SearchUpdaterConstants:
    search_updater_constants_dict={
        'v2':{
            'collection_project_relevance': constants.MONGO_COLLECTION_PROJECT_RELEVANCE,
            'model_extract_name': constants.MODEL_EXTRACTION_NAME
        },
        'v3':{
            'collection_project_relevance': constants.MONGO_COLLECTION_PROJECT_RELEVANCE_V3,
            'model_extract_name': constants.MODEL_EXTRACTION_NAME_V3
        }
    }
    
    @staticmethod
    def create_routing(company_id):
        """
        Build the Elasticsearch routing key for a customer.

        Routing is keyed on the company id alone, so every document for a
        customer (regardless of version: v2 / v3 / 3d) is hashed to the same
        shard. Each customer therefore owns exactly one shard, and every
        put/search scoped to that customer touches only that single shard.
        """
        return str(company_id)

search_updater_constants = SearchUpdaterConstants()