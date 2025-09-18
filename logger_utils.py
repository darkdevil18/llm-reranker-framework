import logging
import colorlog
from tabulate import tabulate
import pandas as pd
from typing import Any, Optional, Dict


__all__ = ["setup_logger", "result_logger", "table_logger", "log_blank", "book_logger"]


def setup_logger(name=None, level=logging.INFO, logfile=None):
    formatter = colorlog.ColoredFormatter(
        "\033[1m%(log_color)s%(message)s",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
    )
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(level)

    if logfile:
        fh = logging.FileHandler(logfile, mode="w")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def log_blank(n=1):
    logger = logging.getLogger()
    for _ in range(n):
        logger.info("")


def truncate_and_align(text, max_width=40):
    text = str(text)
    truncated = text if len(text) <= max_width else text[: max_width - 3] + "..."
    return truncated.ljust(max_width)


def result_logger(
    results: Dict[str, Dict[str, Any]],
    by: Optional[str] = None,
    max_width=40,
    index_name: Optional[str] = None,
):
    """
    Logs nested ranking results dictionary as a pretty table.
    """
    logger = logging.getLogger()
    df = pd.DataFrame.from_dict(results, orient="index")
    df.index.name = "Book Title"
    df.reset_index(inplace=True)

    if by is not None and by in df.columns:
        df.sort_values(by=by, inplace=True)

    df["Book Title"] = df["Book Title"].apply(
        lambda x: truncate_and_align(x, max_width)
    )

    table_str = tabulate(
        df.values.tolist(),
        headers=df.columns.to_list(),
        tablefmt="pretty",
        showindex=False,
    )
    log_blank()
    logger.info("\033[95m" + table_str + "\033[0m")  # Magenta color


def table_logger(df: pd.DataFrame, by=None, max_width=40, showindex=False):
    """
    Logs a DataFrame as a neatly formatted table.
    """
    logger = logging.getLogger()
    if by is not None and by in df.columns:
        df = df.sort_values(by=by).reset_index(drop=True)

    if "Book Title" in df.columns:
        df["Book Title"] = df["Book Title"].apply(
            lambda x: truncate_and_align(x, max_width)
        )

    table_str = tabulate(
        df,
        headers="keys",
        tablefmt="pretty",
        showindex=showindex,
    )
    logger.info("\n" + "\033[94m" + table_str + "\033[0m")


def book_logger(book_list, note=""):
    logger = logging.getLogger()
    logger.info(f"\033[95m\u2192 {note}:")
    for i, book in enumerate(book_list, 1):
        logger.info(f"    {i}. {book}")
