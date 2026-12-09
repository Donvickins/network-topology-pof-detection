from core.utils.schema import ErrorDetail

class InvalidImageException(Exception):
    def __init__(self, details):
        self.message = "Invalid image" if not details else details
        super().__init__(self.message)

    def __str__(self):
        return self.message


class SiteIdNotFoundInImage(Exception):
    def __init__(self, details):
        self.message = "Site ID not found in image" if not details else details
        super().__init__(self.message)

    def __str__(self):
        return self.message


class NoSiteId(Exception):
    def __init__(self, details):
        self.message = "No site id was provided" if not details else details
        super().__init__(self.message)

    def __str__(self):
        return self.message


class APIException(Exception):
    def __init__(
            self,
            status_code: int,
            message: str,
            details: list[ErrorDetail] | None = None,
            headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.message = message
        self.details = details
        self.headers = headers
        super().__init__(message)

    def __str__(self) -> str:
        return self.message
