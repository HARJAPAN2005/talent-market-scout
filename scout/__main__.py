import argparse
import json
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command
from .graph import build, initial
from .analysis import Brief, markdown


def save(result, folder):
    brief = Brief.model_validate(result["brief"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(
        brief.model_dump_json(indent=2), encoding="utf-8"
    )
    (folder / "brief.md").write_text(markdown(brief), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(
        description="Scout four public employer boards for a hiring brief."
    )
    cli.add_argument("role")
    cli.add_argument("location")
    cli.add_argument("--seniority", default="")
    cli.add_argument("--workplace", choices=["Remote", "Hybrid", "OnSite"], default="")
    cli.add_argument("--currency", default="USD")
    cli.add_argument("--out", type=Path, default=Path("runs/latest"))
    args = cli.parse_args()
    flow = build()
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = flow.invoke(
        initial(
            args.role, args.location, args.seniority, args.workplace, args.currency
        ),
        config,
    )
    while result.get("__interrupt__"):
        answers = {
            key: input(question + " ")
            for key, question in result["__interrupt__"][0].value.items()
        }
        result = flow.invoke(Command(resume=answers), config)
    save(result, args.out)
    print(result["brief"]["summary"])
    print(f"Brief and evidence saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
