import json
import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch, mock_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_report as report


def source(pmid, abstract="Source abstract"):
    return {"pmid": pmid, "title": f"Original title {pmid}", "journal": "Source journal",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "abstract": abstract}


def card(pmid, tags=None):
    return {"pmid": pmid, "rank": 99, "title_en": "Made up",
            "title_zh": "Made up", "journal": "Wrong journal", "url": "https://wrong.test/",
            "summary": "Summary", "tags": tags if tags is not None else ["A"],
            "pico": {"population": "Fake"}, "clinical_utility": "高"}


class Response:
    status_code = 200
    def __init__(self, payload):
        self.payload = payload
    def raise_for_status(self):
        pass
    def json(self):
        return {"choices": [{"message": {"content": json.dumps(self.payload)}}]}


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.papers = [source("101"), source("102"), source("103", "")]
        self.data = {"date": "2026-12-27", "count": 3, "papers": self.papers}
        self.sources = report.index_pubmed_sources(self.papers)

    def test_featured_first_and_canonical_fields(self):
        payload = {"date": "fake", "top_picks": [card("101", ["A", "A", "B"]), card(101), card("102")],
                   "all_papers": [card("101"), card("103"), card("103")],
                   "topic_distribution": {"fake": 99}}
        result = report.bind_pubmed_sources(payload, self.sources, self.data["date"])
        self.assertEqual([c["pmid"] for c in result["top_picks"]], ["101", "102"])
        self.assertEqual([c["rank"] for c in result["top_picks"]], [1, 2])
        self.assertEqual([c["pmid"] for c in result["all_papers"]], ["103"])
        self.assertEqual(result["topic_distribution"], {"A": 2, "B": 1})
        self.assertEqual(result["date"], "2026-12-27")
        for c in result["top_picks"] + result["all_papers"]:
            self.assertEqual(c["title_en"], self.sources[c["pmid"]]["title"])
            self.assertEqual(c["journal"], "Source journal")
            self.assertEqual(c["url"], self.sources[c["pmid"]]["url"])
            self.assertNotIn("title_zh", c)
        missing = result["all_papers"][0]
        self.assertNotIn("pico", missing)
        self.assertIn("未提供摘要", missing["summary"])
        html = report.generate_html(result)
        self.assertIn("📊 3 篇文獻", html)
        self.assertEqual(re.findall(r'pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/', html),
                         ["101", "102", "103"])
        self.assertNotIn("Made up", html)
        self.assertNotIn("Wrong journal", html)

    def test_unknown_missing_and_empty_cards_rejected(self):
        for entries in ([card("999")], [card(None)], [card(True)], [card("101"), card("999")], []):
            with self.subTest(entries=entries):
                with self.assertRaises(report.BibliographyError):
                    report.bind_pubmed_sources({"top_picks": entries, "all_papers": []},
                                               self.sources, self.data["date"])

    def run_main(self, data, responses, existing=True):
        input_file = mock_open(read_data=json.dumps(data))
        output_file = mock_open()
        def open_file(path, mode, **kwargs):
            if path == "papers.json" and mode == "r":
                return input_file(path, mode, **kwargs)
            if path == "report.html" and mode == "w":
                return output_file(path, mode, **kwargs)
            raise AssertionError(f"Unexpected file access: {path} ({mode})")

        with patch.object(sys, "argv", ["generate_report.py", "--input", "papers.json",
                   "--output", "report.html", "--api-key", "test-key"]), patch.object(
                   report, "ALL_MODELS", ["primary", "fallback"]), patch.object(
                   report.httpx, "post", side_effect=[Response(r) for r in responses]) as post, patch(
                   "builtins.open", side_effect=open_file), patch.object(report.os, "makedirs"):
            try:
                report.main()
                status = 0
            except SystemExit as e:
                status = e.code
            if output_file.called:
                html = "".join(c.args[0] for c in output_file().write.call_args_list)
            else:
                # No output open/write, so existing files remain untouched.
                html = "retained existing report" if existing else None
            return status, html, post.call_count

    def test_entrypoint_invalid_primary_fallback_success(self):
        status, html, calls = self.run_main(self.data, [
            {"top_picks": [card("999")], "all_papers": []},
            {"top_picks": [card("101"), card("101")], "all_papers": [card("102"), card("101")]}])
        self.assertEqual((status, calls), (0, 2))
        self.assertIn("📊 2 篇文獻", html)

    def test_entrypoint_both_models_invalid_no_file_change(self):
        responses = [{"top_picks": [card("999")], "all_papers": []},
                     {"top_picks": [], "all_papers": []}]
        status, html, calls = self.run_main(self.data, responses)
        self.assertEqual((status, html, calls), (1, "retained existing report", 2))
        status, html, calls = self.run_main(self.data, responses, existing=False)
        self.assertEqual((status, html, calls), (1, None, 2))

    def test_empty_and_invalid_fetch(self):
        status, html, calls = self.run_main({"date": "2026-12-27", "count": 0, "papers": []}, [])
        self.assertEqual((status, calls), (0, 0))
        self.assertIn("📊 0 篇文獻", html)
        self.assertIn("2026年12月27日", html)
        status, html, calls = self.run_main({"date": "2026-12-27", "count": 1, "papers": []}, [])
        self.assertEqual((status, html, calls), (1, "retained existing report", 0))


if __name__ == "__main__":
    unittest.main()
