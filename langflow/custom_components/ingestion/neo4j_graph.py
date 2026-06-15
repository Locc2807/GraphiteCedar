from clinical_rag.neo4j_mapper import build_graph_projection
from clinical_rag.clients import Neo4jClient
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class Neo4jClinicalGraphUpserter(Component):
    display_name = "Neo4j Clinical Graph Upserter"
    description = "Upsert clinical graph to Neo4j."
    icon = "network"

    inputs = [
        DataInput(name="normalized_bundle", display_name="Normalized Bundle", info="Normalized clinical bundle."),
    ]

    outputs = [
        Output(display_name="Upsert Report", name="upsert_report", method="upsert"),
    ]

    def upsert(self) -> Data:
        bundle = self.normalized_bundle
        if isinstance(bundle, Data):
            bundle = bundle.data.get("normalized_bundle")
        settings = get_settings()
        client = Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        graph = build_graph_projection(bundle)
        result = client.upsert_graph(graph)
        return Data(data={"upsert_report": result})
