from __future__ import annotations

from pathlib import Path

import pytest

from sigeval.config import apply_override, load_config
from sigeval.dataset import DatasetError, load_dataset

from .conftest import DEMO


def write(tmp_path: Path, text: str, name: str = "d.jsonl") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


class TestDataset:
    def test_demo_dataset_is_valid(self) -> None:
        ds = load_dataset(DEMO / "dataset.jsonl")
        assert len(ds) == 40
        assert "statistics" in ds.tags
        assert all(c.reference and c.relevant_doc_ids for c in ds)

    def test_comments_and_context(self, tmp_path: Path) -> None:
        p = write(
            tmp_path,
            '// comment\n\n{"id": "a", "question": "q", "context": [{"id": "d", "text": "t"}]}\n',
        )
        ds = load_dataset(p)
        assert ds.cases[0].context[0].id == "d"
        assert len(ds.hash) == 16

    def test_line_numbers_in_errors(self, tmp_path: Path) -> None:
        p = write(tmp_path, '{"id": "a", "question": "q"}\n{oops}\n')
        with pytest.raises(DatasetError, match=":2: invalid JSON"):
            load_dataset(p)

    def test_schema_error(self, tmp_path: Path) -> None:
        p = write(tmp_path, '{"id": "a"}\n')
        with pytest.raises(DatasetError, match=":1:"):
            load_dataset(p)

    def test_duplicates(self, tmp_path: Path) -> None:
        p = write(tmp_path, '{"id": "a", "question": "q"}\n{"id": "a", "question": "r"}\n')
        with pytest.raises(DatasetError, match="duplicate case ids: a"):
            load_dataset(p)

    def test_empty_and_missing(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="empty"):
            load_dataset(write(tmp_path, "\n"))
        with pytest.raises(DatasetError, match="not found"):
            load_dataset(tmp_path / "nope.jsonl")

    def test_filter(self) -> None:
        ds = load_dataset(DEMO / "dataset.jsonl")
        assert all("llm" in c.tags for c in ds.filter(["llm"]))
        assert len(ds.filter(limit=3)) == 3

    def test_fingerprint_ignores_metadata(self) -> None:
        from sigeval.types import Case

        a = Case(id="x", question="q", metadata={"source": 1})
        b = Case(id="x", question="q", metadata={"source": 2})
        assert a.fingerprint() == b.fingerprint()
        assert a.fingerprint() != Case(id="x", question="q2").fingerprint()


class TestConfig:
    def test_demo_config_resolves_paths(self) -> None:
        cfg = load_config(DEMO / "baseline.yaml")
        assert Path(cfg.dataset).exists()
        assert Path(cfg.target["callable"].rsplit(":", 1)[0]).exists()
        assert Path(cfg.target["watch"][0]).exists()
        assert cfg.gate.metrics["token_f1"].min == 0.40

    def test_overrides(self) -> None:
        cfg = load_config(
            DEMO / "baseline.yaml", ["target.params.top_k=1", "name=exp", "run.concurrency=2"]
        )
        assert cfg.target["params"]["top_k"] == 1
        assert cfg.name == "exp"
        assert cfg.run.concurrency == 2

    def test_override_errors(self) -> None:
        with pytest.raises(ValueError, match="key=value"):
            apply_override({}, "novalue")
        with pytest.raises(ValueError, match="not a mapping"):
            apply_override({"a": 1}, "a.b=2")

    def test_env_interpolation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EG_MODEL", "gpt-x")
        p = write(
            tmp_path,
            "dataset: d.jsonl\ntarget: {kind: openai, model: '${EG_MODEL}', "
            "base_url: '${EG_URL:-http://localhost:4000}'}\nmetrics: [token_f1]\n",
            "c.yaml",
        )
        cfg = load_config(p)
        assert cfg.target["model"] == "gpt-x"
        assert cfg.target["base_url"] == "http://localhost:4000"

    def test_missing_env_var(self, tmp_path: Path) -> None:
        p = write(
            tmp_path,
            "dataset: d\ntarget: {kind: openai, model: '${EG_NOPE_123}'}\nmetrics: [token_f1]\n",
            "c.yaml",
        )
        with pytest.raises(KeyError, match="EG_NOPE_123"):
            load_config(p)

    def test_unknown_key_rejected(self, tmp_path: Path) -> None:
        p = write(tmp_path, "dataset: d\ntarget: {kind: python}\nmetrics: []\ntypo: 1\n", "c.yaml")
        with pytest.raises(ValueError, match="typo"):
            load_config(p)
