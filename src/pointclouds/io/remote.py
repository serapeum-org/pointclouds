"""Sources on a server, reached through `fsspec`.

The library is the optional `[cloud]` extra. It is imported when a URL is opened and not before, so everything else
works without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from pointclouds.errors import MissingExtraError

__all__ = ["Url"]


@dataclass(frozen=True)
class Url:
    """The address of a source on a server, such as `https://...` or `s3://...`.

    Attributes:
        address: the address as it was given.
    """

    address: str

    @classmethod
    def of(cls, source: Any) -> Url | None:
        """Return the address when a source is one.

        Args:
            source: a path, a URL or a file object.

        Returns:
            The address, or `None` for anything that is on this machine.

        Examples:
            - Only text with a scheme is an address:
                ```python
                >>> Url.of("s3://bucket/tile.copc.laz")
                Url(address='s3://bucket/tile.copc.laz')
                >>> Url.of("tiles/tile.copc.laz") is None
                True

                ```
        """
        return cls(source) if isinstance(source, str) and "://" in source else None

    @property
    def name(self) -> str:
        """The last part of the path, without the query a signed address ends in.

        Examples:
            - What a message can show, without giving the signature away:
                ```python
                >>> Url("https://host/tiles/a.copc.laz?sig=secret").name
                'a.copc.laz'

                ```
        """
        return PurePosixPath(urlsplit(self.address).path).name

    def locate(self) -> tuple[Any, str]:
        """Find the filesystem the address is on.

        Returns:
            The `fsspec` filesystem, and the path on it.

        Raises:
            MissingExtraError: when the `[cloud]` extra is not installed.

        Examples:
            - The filesystem keeps what was fetched:
                ```python
                >>> fs, path = Url("memory://tiles/a.laz").locate()  # doctest: +SKIP
                >>> fs.exists(path)  # doctest: +SKIP
                False

                ```
        """
        try:
            import fsspec
        except ModuleNotFoundError as exc:
            raise MissingExtraError(
                "reading from a URL needs the optional cloud stack (fsspec). Install it with: "
                "pip install pointclouds[cloud]"
            ) from exc
        fs, _, (path,) = fsspec.get_fs_token_paths(self.address)
        return fs, path

    def open(self) -> Any:
        """Open the file where it is, so that only the parts that are read are fetched.

        Returns:
            The open file, for the caller to close.

        Raises:
            MissingExtraError: when the `[cloud]` extra is not installed.

        Examples:
            - The first bytes of a file on a server:
                ```python
                >>> with Url("https://host/a.copc.laz").open() as handle:  # doctest: +SKIP
                ...     handle.read(4)
                b'LASF'

                ```
        """
        fs, path = self.locate()
        return fs.open(path, "rb")
