class AppError(Exception):
    """An expected failure with a message suitable for the local UI."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
