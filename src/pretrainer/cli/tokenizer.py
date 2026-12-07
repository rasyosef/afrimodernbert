"""`pretrainer tokenizer ...` commands."""

from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.table import Table

from ..config import TokenizerTrainingConfig

app = typer.Typer(help="Train and publish tokenizers.", no_args_is_help=True)
console = Console()

DATA = "Dataset"
TOK = "Tokenizer"
OUT = "Output"


def _csv(value: Optional[str]) -> Optional[list[str]]:
    return None if value is None else [v.strip() for v in value.split(",") if v.strip()]


def _parse_repeat(value: str) -> dict[str, int]:
    out = {}
    for item in _csv(value) or []:
        name, sep, k = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected SUBSET=FACTOR, got {item!r}", param_hint="--repeat")
        out[name.strip()] = int(k)
    return out


def _parse_tiers(value: str) -> list[list[int]]:
    out = []
    for item in _csv(value) or []:
        threshold, sep, factor = item.partition(":")
        if not sep:
            raise typer.BadParameter(
                f"expected THRESHOLD:FACTOR, got {item!r}", param_hint="--upsample-tiers"
            )
        out.append([int(threshold.replace("_", "")), int(factor)])
    return out


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


@app.command()
def train(
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", exists=True, dir_okay=False,
        help="JSON config file. CLI flags override its values.",
    ),
    # Tokenizer
    model_type: Optional[str] = typer.Option(
        None, help="Architecture preset: modernbert | roberta | bert | bert-uncased.", rich_help_panel=TOK
    ),
    base_tokenizer: Optional[str] = typer.Option(
        None, help="Tokenizer (HF id or path) whose pipeline/specials to reuse. Default: from preset.",
        rich_help_panel=TOK,
    ),
    vocab_size: Optional[int] = typer.Option(None, help="Target vocabulary size.", rich_help_panel=TOK),
    min_frequency: Optional[int] = typer.Option(
        None, help="Minimum pair frequency for a merge.", rich_help_panel=TOK
    ),
    model_max_length: Optional[int] = typer.Option(
        None, help="Max sequence length stored in the tokenizer. Default: from preset.",
        rich_help_panel=TOK,
    ),
    special_tokens: Optional[str] = typer.Option(
        None, help="Comma-separated extra special tokens to add.", rich_help_panel=TOK
    ),
    batch_size: Optional[int] = typer.Option(
        None, help="Documents per batch fed to the trainer.", rich_help_panel=TOK
    ),
    # Dataset
    dataset: Optional[str] = typer.Option(
        None, help="HF dataset id, or text/json/parquet/csv with --data-files.", rich_help_panel=DATA
    ),
    subsets: Optional[str] = typer.Option(
        None, "--subsets", "--languages",
        help="Comma-separated dataset configs, e.g. swh_Latn,amh_Ethi.", rich_help_panel=DATA,
    ),
    data_files: Optional[list[str]] = typer.Option(
        None, help="Data file(s)/glob(s) for builder datasets. Repeatable.", rich_help_panel=DATA
    ),
    split: Optional[str] = typer.Option(None, help="Dataset split.", rich_help_panel=DATA),
    text_column: Optional[str] = typer.Option(None, help="Column holding the text.", rich_help_panel=DATA),
    max_docs: Optional[int] = typer.Option(
        None, help="Max documents per subset (randomly sampled).", rich_help_panel=DATA
    ),
    repeat: Optional[str] = typer.Option(
        None, help="Upsample subsets: lug_Latn=3,gaz_Latn=2.", rich_help_panel=DATA
    ),
    upsample_tiers: Optional[str] = typer.Option(
        None, help="Upsample by size: 50000:3,150000:2 (fewer than 50k docs -> 3x, ...).",
        rich_help_panel=DATA,
    ),
    max_chars_per_doc: Optional[int] = typer.Option(
        None, help="Truncate documents to this many characters.", rich_help_panel=DATA
    ),
    streaming: Optional[bool] = typer.Option(
        None, "--streaming/--no-streaming", help="Stream data instead of downloading it.",
        rich_help_panel=DATA,
    ),
    num_proc: Optional[int] = typer.Option(
        None, help="Processes for non-streaming downloads.", rich_help_panel=DATA
    ),
    seed: Optional[int] = typer.Option(None, help="Shuffle seed.", rich_help_panel=DATA),
    # Output
    output_dir: Optional[str] = typer.Option(None, "--output-dir", "-o", rich_help_panel=OUT),
    push_to_hub: Optional[bool] = typer.Option(
        None, "--push-to-hub/--no-push-to-hub", help="Upload the result to the HF Hub.",
        rich_help_panel=OUT,
    ),
    hub_repo_id: Optional[str] = typer.Option(None, help="Hub repo, e.g. user/my-tokenizer.", rich_help_panel=OUT),
    private: Optional[bool] = typer.Option(
        None, "--private/--public", help="Hub repo visibility.", rich_help_panel=OUT
    ),
    print_config: bool = typer.Option(
        False, "--print-config", help="Print the resolved config as JSON and exit."
    ),
) -> None:
    """Train a new tokenizer on a (streamed) dataset, fineweb-2 by default.

    Example: pretrainer tokenizer train --subsets swh_Latn,amh_Ethi --vocab-size 32768 --max-docs 100000
    """
    overrides = _drop_none({
        "model_type": model_type,
        "base_tokenizer": base_tokenizer,
        "vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "model_max_length": model_max_length,
        "new_special_tokens": _csv(special_tokens),
        "batch_size": batch_size,
        "output_dir": output_dir,
        "push_to_hub": push_to_hub,
        "hub_repo_id": hub_repo_id,
        "hub_private": private,
        "dataset": _drop_none({
            "path": dataset,
            "subsets": _csv(subsets),
            "data_files": data_files or None,
            "split": split,
            "text_column": text_column,
            "max_docs_per_subset": max_docs,
            "repeat": _parse_repeat(repeat) if repeat is not None else None,
            "upsample_tiers": _parse_tiers(upsample_tiers) if upsample_tiers is not None else None,
            "max_chars_per_doc": max_chars_per_doc,
            "streaming": streaming,
            "num_proc": num_proc,
            "seed": seed,
        }),
    })
    try:
        base = TokenizerTrainingConfig.from_json_file(config) if config else TokenizerTrainingConfig()
        cfg = base.update(overrides).resolved()
    except (ValueError, TypeError) as e:
        raise typer.BadParameter(str(e)) from None

    if print_config:
        typer.echo(cfg.to_json_string(), nl=False)
        raise typer.Exit()

    from ..tokenizer.train import train_tokenizer

    try:
        result = train_tokenizer(cfg)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1) from None
    _print_summary(result)


@app.command()
def push(
    local_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Saved tokenizer folder."),
    repo_id: str = typer.Argument(..., help="Hub repo, e.g. user/my-tokenizer."),
    private: bool = typer.Option(False, "--private/--public", help="Hub repo visibility."),
) -> None:
    """Upload a trained tokenizer folder to the Hugging Face Hub."""
    from ..hub import push_folder_to_hub

    url = push_folder_to_hub(local_dir, repo_id, private=private)
    console.print(f"[green]Pushed[/green] {local_dir} -> {url}")


def _print_summary(result) -> None:
    stats = result.stats
    table = Table(title="Corpus", show_edge=False)
    table.add_column("subset")
    table.add_column("docs", justify="right")
    table.add_column("repeat", justify="right")
    table.add_column("chars", justify="right")
    for s in stats["subsets"]:
        table.add_row(s["subset"], f"{s['docs']:,}", f"{s['repeat']}x", f"{s['chars']:,}")
    console.print(table)

    vocab, padded = stats["vocab_size"], stats["vocab_size_padded_to_64"]
    specials = ", ".join(f"{v['token']}={v['id']}" for v in stats["special_tokens"].values())
    console.print(
        f"\n[bold green]Done[/bold green] in {stats['training_seconds']}s: "
        f"vocab {vocab:,}" + (f" (pads to {padded:,})" if padded != vocab else "")
        + f", max length {stats['model_max_length']}"
    )
    console.print(f"Special tokens: {specials}")
    console.print(f"Sample: {' '.join(stats['sample']['tokens'][:24])}")
    if result.output_dir:
        console.print(f"Saved to [bold]{result.output_dir}[/bold]")
