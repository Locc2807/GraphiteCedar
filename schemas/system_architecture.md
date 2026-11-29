# Kiến trúc hệ thống cuối cùng

## 1) Ingestion flow
Input là file JSON structured theo `clinical_json_schema.json`. Mỗi file là một patient record gồm nhiều `examination`. Hệ thống ingest theo hướng **canonical-first**: dữ liệu gốc được lưu nguyên vào PostgreSQL, sau đó mới sinh các projection cần cho retrieval.

Luồng:
`Patient JSON file -> PostgreSQL canonical tables -> Qdrant searchable chunks -> Neo4j patient projection`

và một luồng tách biệt (nằm trong cùng 1 flow nhưng không nối với nhau)
`External medical knowledge -> Neo4j medical knowledge graph`

### Nguyên tắc dữ liệu
- PostgreSQL là nguồn chuẩn cho toàn bộ dữ liệu bệnh nhân.
- Qdrant chỉ giữ các đoạn text/search payload cần cho semantic retrieval.
- Neo4j giữ:
  - patient projection từ dữ liệu bệnh nhân
  - medical knowledge graph từ nguồn y khoa bên ngoài
- Không dùng graph để copy lại toàn bộ dữ liệu relational.
- Không sinh derived facts/evidence tables riêng; retrieval lấy trực tiếp từ canonical tables + Qdrant + Neo4j.

## 2) Chunking strategy
Vì JSON đã structured, chunk không nên cắt theo token kiểu tài liệu dài. Chunk unit nên là:
- patient snapshot
- examination
- image_analyse
- test panel
- test item
- prescription
- drug item

Mỗi chunk cần có payload rõ ràng: `patient_ref_code`, `examination_ref_code`, `chunk_type`, `source_field`, `text`, `date_of_examination`, và các khóa phụ trợ tương ứng.

## 3) Query flow
Luồng online:
`User query -> Agent core loop -> retrieval tools (SQL / Neo4j / Qdrant / memory) -> reranker -> context fusion -> prompt builder -> Agent -> Safety validator SLM -> final output`

- Agent đóng vai trò orchestration chính.
- Memory manager là một component duy nhất nhưng expose nhiều tools: `get_memory`, `search_memory`, `add_memory`, `update_memory`, `delete_memory`.
- Safety validator là một SLM riêng và nằm cuối flow.
- Không dùng deterministic guard ở giai đoạn này.

## 4) Neo4j responsibility
Neo4j phải tách thành hai lớp:
- `patient graph`: patient, examination, medication, lab, diagnosis, symptom links được build từ JSON bệnh nhân.
- `medical knowledge graph`: drug interactions, contraindications, guideline relations, disease hierarchy, symptom relations, lab interpretation rules được ingest từ nguồn ngoài.

Quan hệ y khoa không có trong JSON bệnh nhân thì không được “bịa” ra từ JSON; chúng phải đến từ source ngoài hoặc từ rule/ontology mapping.

## 5) Memory
Tách 2 bảng:
- `memory_profile`: preference, episodic/contextual memory
- `memory_clinical`: allergy, family history, chronic conditions, clinically relevant facts

Memory được ghi trực tiếp vào PostgreSQL bởi Memory Manager.

## 6) Production priorities
Ưu tiên:
1. Accuracy
2. Safety
3. Maintainability
4. Latency
5. Cost
