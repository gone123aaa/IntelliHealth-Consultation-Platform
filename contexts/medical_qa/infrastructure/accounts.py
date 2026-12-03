"""账号装载与密码校验。

职责：
- 从 `AUTH_USERS` 解析 `用户名:密码:角色` 的三元组，得到一个不可变的账号表。
- 用常量时间比较校验密码。

设计取舍：
- **不建用户表**：本版本按决策只支持两三个预置账号，账号就是配置文件的一部分。
- **密码明文写在配置文件里**：`AUTH_USERS` 的值就是密钥，散列只会制造安全感而没有实际收益
  （能读到配置的人本来就能读到明文）。这条边界必须写进文档，公网部署前必须替换成
  账号表 + 散列 + 管理员改密。
"""

from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# 角色 → 中文名，用于日志与界面
ROLE_LABELS = {"user": "咨询人员", "admin": "系统管理员"}


@dataclass(frozen=True, slots=True)
class Account:
    """一个可登录账号。

    Attributes:
        username: 登录名。
        password: 明文密码（来源为配置文件，内存中不外传）。
        role: `user` 或 `admin`。
    """

    username: str
    password: str
    role: str

    @property
    def is_admin(self) -> bool:
        """是否为管理员。

        Returns:
            True 表示管理员。
        """
        return self.role == "admin"


def parse_accounts(raw: str) -> tuple[Account, ...]:
    """解析账号配置。

    Args:
        raw: 形如 `consultant:pass:user,admin:pass:admin` 的字符串。

    Returns:
        账号元组；格式错误的条目会被跳过并记日志，不会因一条写错就整体不可用。
    """
    accounts: list[Account] = []
    seen: set[str] = set()
    for chunk in (raw or "").split(","):
        item = chunk.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            logger.warning("ignoring malformed auth_users entry (expected name:password:role)")
            continue
        username, password, role = (part.strip() for part in parts)
        if not username or not password or role not in ROLE_LABELS:
            logger.warning("ignoring auth_users entry with empty field or unknown role: %r", role)
            continue
        if username in seen:
            logger.warning("ignoring duplicated auth_users entry: %s", username)
            continue
        seen.add(username)
        accounts.append(Account(username=username, password=password, role=role))
    return tuple(accounts)


class AccountBook:
    """账号表的只读视图。

    Attributes:
        _accounts: 用户名 → 账号。
    """

    def __init__(self, accounts: tuple[Account, ...] = ()) -> None:
        """初始化账号表。

        Args:
            accounts: 已解析的账号。
        """
        self._accounts = {account.username: account for account in accounts}

    @property
    def configured(self) -> bool:
        """是否配置了任何账号。

        Returns:
            True 表示至少有一个账号可用。
        """
        return bool(self._accounts)

    def authenticate(self, username: str, password: str) -> Account | None:
        """校验用户名与密码。

        Args:
            username: 登录名。
            password: 明文密码。

        Returns:
            校验通过的账号；用户名不存在或密码错误返回 None。

        无论用户名是否存在都做一次比较，避免通过响应时间枚举用户名。
        """
        account = self._accounts.get(username)
        expected = account.password if account is not None else ""
        matches = hmac.compare_digest(expected.encode(), (password or "").encode())
        if account is None or not matches:
            return None
        return account

    def get(self, username: str) -> Account | None:
        """按用户名取账号。

        Args:
            username: 登录名。

        Returns:
            账号或 None。
        """
        return self._accounts.get(username)
