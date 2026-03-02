"""Define logger and its format."""

import logging
from rich.logging import RichHandler


def setup_logger(level: int = logging.INFO) -> logging.Logger:
    FORMAT = "%(message)s"
    logging.basicConfig(
        level=level, format=FORMAT, datefmt="[%X]", handlers=[RichHandler()]
    )

    return logging.getLogger("rich")


logger = setup_logger()


if __name__ == "__main__":
    logger = setup_logger(logging.DEBUG)
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")
