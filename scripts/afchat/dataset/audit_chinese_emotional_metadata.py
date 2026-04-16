import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


AFCHAT_ROOT = Path(__file__).resolve().parents[1]
if str(AFCHAT_ROOT) not in sys.path:
    sys.path.insert(0, str(AFCHAT_ROOT))

from metadata_contract import (  # noqa: E402
    REQUIRED_META_FIELDS,
    detect_language,
    is_generic_audio_caption,
    load_jsonl,
    metadata_issues,
    normalize_metadata_record,
    safe_string,
)


def parse_args():
    repo_root = Path(__file__).resolve().parents[3]
    default_input = repo_root / "data" / "afchat" / "metadata" / "audio_metadata_cn.jsonl"

    parser = argparse.ArgumentParser(
        description="Audit AF-chat metadata JSONL files for schema gaps and emotional-audio quality signals."
    )
    parser.add_argument("--input", default=str(default_input), help="Path to the metadata JSONL file.")
    parser.add_argument(
        "--report-json",
        default="",
        help="Optional path to save the audit summary as JSON.",
    )
    parser.add_argument(
        "--normalized-output",
        default="",
        help="Optional path to write a normalized JSONL copy with required fields backfilled.",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=3,
        help="How many example filenames to keep per issue type.",
    )
    return parser.parse_args()


def audit_metadata(input_path: Path, sample_limit: int):
    stats = Counter()
    issue_counter = Counter()
    transcript_language_counter = Counter()
    caption_language_counter = Counter()
    missing_after_normalization = Counter()
    sample_by_issue = defaultdict(list)
    error_examples = []
    normalized_records = []

    for index, record in enumerate(load_jsonl(str(input_path)), start=1):
        stats["rows_total"] += 1
        status = safe_string(record.get("status")) or "unknown"
        stats[f"status:{status}"] += 1

        if status != "success":
            if len(error_examples) < sample_limit:
                error_examples.append(
                    {
                        "filename": safe_string(record.get("filename")),
                        "status": status,
                        "error_msg": safe_string(record.get("error_msg")),
                    }
                )
            continue

        normalized = normalize_metadata_record(record)
        normalized_records.append(normalized)
        meta_data = normalized.get("meta_data", {})

        transcript_language_counter[detect_language(meta_data.get("transcript", ""))] += 1
        caption_language_counter[detect_language(meta_data.get("caption", ""))] += 1

        if is_generic_audio_caption(meta_data.get("audio_caption", "")):
            stats["generic_audio_caption_rows"] += 1

        for field in REQUIRED_META_FIELDS:
            if not safe_string(meta_data.get(field)):
                missing_after_normalization[field] += 1

        issues = metadata_issues(record.get("meta_data"))
        for issue in issues:
            issue_counter[issue] += 1
            if len(sample_by_issue[issue]) < sample_limit:
                sample_by_issue[issue].append(
                    {
                        "filename": safe_string(record.get("filename")),
                        "row_index": index,
                    }
                )

    summary = {
        "input": str(input_path),
        "row_counts": dict(stats),
        "transcript_languages_after_normalization": dict(transcript_language_counter),
        "caption_languages_after_normalization": dict(caption_language_counter),
        "missing_required_fields_after_normalization": dict(missing_after_normalization),
        "issue_counts_before_normalization": dict(issue_counter.most_common()),
        "issue_examples": dict(sample_by_issue),
        "error_examples": error_examples,
        "normalized_success_rows": len(normalized_records),
    }
    return summary, normalized_records


def print_summary(summary):
    print(f"Input: {summary['input']}")
    print("Row counts:")
    for key, value in sorted(summary["row_counts"].items()):
        print(f"  {key}: {value}")

    print("Transcript languages after normalization:")
    for key, value in sorted(summary["transcript_languages_after_normalization"].items()):
        print(f"  {key}: {value}")

    print("Caption languages after normalization:")
    for key, value in sorted(summary["caption_languages_after_normalization"].items()):
        print(f"  {key}: {value}")

    print("Missing required fields after normalization:")
    for field in REQUIRED_META_FIELDS:
        print(f"  {field}: {summary['missing_required_fields_after_normalization'].get(field, 0)}")

    print("Top issue counts before normalization:")
    for issue, value in list(summary["issue_counts_before_normalization"].items())[:10]:
        print(f"  {issue}: {value}")


def write_normalized_jsonl(output_path: Path, normalized_records):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in normalized_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    input_path = Path(args.input)
    summary, normalized_records = audit_metadata(input_path, sample_limit=args.sample_limit)
    print_summary(summary)

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

    if args.normalized_output:
        write_normalized_jsonl(Path(args.normalized_output), normalized_records)


if __name__ == "__main__":
    main()
