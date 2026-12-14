"""Checks for GPAC segmentation, sampling and the annotation workflow.

The tags used here are placeholders in temporary folders, not real annotations.
"""

import io

import pytest

from src import gpac, gpac_annotation as annotation


def test_two_wordspaces_end_a_sentence_without_a_space():
    text = "ሀ ለ ሐ፡፡መ ሠ?ረ!! ሰ::ሸ"
    assert list(gpac.iter_sentences(io.StringIO(text))) == ["ሀ ለ ሐ።", "መ ሠ?", "ረ!!", "ሰ።", "ሸ"]


def test_segmentation_does_not_depend_on_chunk_size():
    text = "ሀ ለ፡፡ሐ መ::ሠ ረ።\nሰ ሸ?" * 3
    whole = list(gpac.iter_sentences(io.StringIO(text)))
    for size in (1, 2, 3, 7):
        assert list(gpac.iter_sentences(io.StringIO(text), chunk_size=size)) == whole


def test_sample_is_seeded_distinct_and_filtered():
    good = [f"ሀ ለ ሐ መ {n}።" for n in range(30)]
    chosen, counts = gpac.select_sentences(good + good + ["ሀ።", "a b c d e።"], size=10)
    assert chosen == gpac.select_sentences(good + good + ["ሀ።", "a b c d e።"], size=10)[0]
    assert len({text for _, text in chosen}) == 10
    assert counts["too_short"] == 1 and counts["mostly_not_amharic"] == 1


def fill(path, tag_for):
    rows = annotation.read_table(path)
    gpac.write_table(path, annotation.SHEET_HEADER,
                     [[r["gold_id"], r["sentence_id"], r["token_index"], r["word"], tag_for(r)] for r in rows],
                     delimiter="\t")


def test_single_annotator(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("".join(f"ሀ ለ ሐ {n} ።\n" for n in range(30)), encoding="utf-8")
    sheets, gold = tmp_path / "sheets", tmp_path / "gold.tsv"
    annotation.make_sheets(str(sample), str(sheets))
    for person in annotation.PEOPLE:
        fill(sheets / f"{person}_primary.tsv", lambda r: "N")
    annotation.build_single_gold(str(sheets), "model", str(tmp_path), str(gold), "Test Person")
    assert len(annotation.read_table(gold)) == 100
    assert "none (single annotator)" in (tmp_path / "gpac_annotators.csv").read_text()


def test_one_annotator_on_some_sentences(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("".join(f"ሀ ለ ሐ {n} ።\n" for n in range(30)), encoding="utf-8")
    sheets, gold = tmp_path / "sheets", tmp_path / "gold.tsv"
    annotation.make_sheets(str(sample), str(sheets))
    for person in annotation.PEOPLE:
        fill(sheets / f"{person}_primary.tsv", lambda r: "N")
        fill(sheets / f"{person}_second.tsv", lambda r: "N")
    manifest = sheets / "gold_ids.csv"
    text = manifest.read_text(encoding="utf-8").replace(",P4,P3", ",,P3")
    manifest.write_text(text, encoding="utf-8")
    (sheets / "P4_primary.tsv").unlink()
    annotation.agreement(str(sheets), "model", str(tmp_path))
    assert (tmp_path / "gpac_annotation_agreement.csv").read_text().splitlines()[-1].startswith("all,80,80,")
    annotation.build_gold(str(sheets), "model", str(tmp_path), str(gold))
    assert len(annotation.read_table(gold)) == 100
    manifest.write_text(text.replace(",,P3", ",,"), encoding="utf-8")
    with pytest.raises(SystemExit, match="Nobody is assigned"):
        annotation.build_gold(str(sheets), "model", str(tmp_path), str(gold))


def test_annotation_round_trip(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("".join(f"ሀ ለ ሐ {n} ።\n" for n in range(30)), encoding="utf-8")
    sheets, gold = tmp_path / "sheets", tmp_path / "gold.tsv"
    annotation.make_sheets(str(sample), str(sheets))

    with pytest.raises(SystemExit, match="no tag"):
        annotation.agreement(str(sheets), "model", str(tmp_path))
    for person in annotation.PEOPLE:
        fill(sheets / f"{person}_primary.tsv", lambda r: "N")
        fill(sheets / f"{person}_second.tsv",
             lambda r: "V" if (r["gold_id"], r["token_index"]) == ("G01", "0") else "N")
    annotation.agreement(str(sheets), "model", str(tmp_path))
    overall = (tmp_path / "gpac_annotation_agreement.csv").read_text().splitlines()[-1]
    assert overall.startswith("all,99,100,")

    with pytest.raises(SystemExit, match="adjudication needs"):
        annotation.build_gold(str(sheets), "model", str(tmp_path), str(gold))
    table = tmp_path / "gpac_adjudication.tsv"
    table.write_text(table.read_text(encoding="utf-8").rstrip("\n\t") + "\tN\ttest\n", encoding="utf-8")
    annotation.build_gold(str(sheets), "model", str(tmp_path), str(gold))
    assert len(annotation.read_table(gold)) == 100

    with pytest.raises(SystemExit, match="not overwriting"):
        annotation.make_sheets(str(sample), str(sheets))
