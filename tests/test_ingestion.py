from __future__ import annotations

import shutil

from conftest import PAPERS

from quantrag.retrieval.index import HybridIndex, connect


def test_ingestion_is_incremental(system, tmp_path):
    before = system.index.count()
    again = system.ingest(PAPERS)
    assert {r.status for r in again} == {"unchanged"}
    assert system.index.count() == before

    forced = system.ingest(PAPERS, force=True)
    assert {r.status for r in forced} == {"indexed"}
    assert system.index.count() == before


def test_changed_file_is_reindexed_without_duplicates(system, tmp_path):
    copy = tmp_path / "01_bollinger_mean_reversion.md"
    shutil.copy(PAPERS / copy.name, copy)
    assert system.ingest(copy)[0].status == "unchanged"

    copy.write_text(copy.read_text(encoding="utf-8") + "\n\n## 5. Extra\n\nA new section.\n", encoding="utf-8")
    result = system.ingest(copy)[0]
    assert result.status == "indexed"
    assert system.index.count("01_bollinger_mean_reversion") == result.children


def test_document_is_reindexed_when_the_vector_index_lost_it(system):
    system.index = HybridIndex(connect(":memory:", system.settings.storage_dir), "fresh")
    system.ingestor.index = system.index
    assert {r.status for r in system.ingest(PAPERS)} == {"indexed"}


def test_documents_can_be_removed(system):
    assert system.ingestor.remove("02_ou_pairs_trading")
    assert system.index.count("02_ou_pairs_trading") == 0
    assert "02_ou_pairs_trading" not in {d["doc_id"] for d in system.documents()}
    assert not system.store.parents_of("02_ou_pairs_trading")
