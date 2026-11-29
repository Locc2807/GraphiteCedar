"""Knowledge fetcher: maps clinical entity strings to standard ontology IDs.

This module deliberately stays small: a single ``KnowledgeFetcher`` class
with synchronous wrappers around the public RxNav / NLM Clinical Tables
endpoints.  The fetcher is used by the Langflow ``KnowledgeGraphBuilder``
component, but the fetcher does NOT need to be in the synchronous
ingestion path; it is allowed to take seconds per call without blocking
the request that initiated the upload.
"""
