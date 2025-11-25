import logging
import sys

# Color codes
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"


class ColorFormatter(logging.Formatter):
    def format(self, record):
        if record.levelno == logging.INFO:
            prefix = BLUE + "[INFO]" + RESET
        elif record.levelno == logging.WARNING:
            prefix = YELLOW + "[WARN]" + RESET
        elif record.levelno == logging.ERROR:
            prefix = RED + "[ERROR]" + RESET
        else:
            prefix = GREEN + "[LOG]" + RESET

        return f"{prefix} {record.msg}"


def get_logger(name="app"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColorFormatter())

    if not logger.handlers:
        logger.addHandler(handler)

    return logger
