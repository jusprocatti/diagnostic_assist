import argparse
import json

from diagnostic_assist import DiagnosticAssist, translate_analysis_for_dispatcher


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic Assist")
    parser.add_argument("--data", default="sample_cases.json")
    parser.add_argument("--family", required=True)
    parser.add_argument("--type", dest="equipment_type")
    parser.add_argument("--description", required=True)
    parser.add_argument("--language", choices=("en", "fr", "de"), default="en")
    parser.add_argument(
        "--questions-only",
        action="store_true",
        help="Generate customer intake questions instead of dispatcher analysis",
    )
    args = parser.parse_args()

    assist = DiagnosticAssist.from_json(args.data)
    if args.questions_only:
        result = {
            "questions": assist.select_questions(
                args.description,
                language=args.language,
            )
        }
    else:
        result = translate_analysis_for_dispatcher(
            assist.analyze(args.description, args.family, args.equipment_type)
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

